"""
Dataset versions: create, read, compare.

Rules:
- A version never changes (immutable). New data = new version.
- v1 = the user's original file, byte for byte.
- Version numbers are assigned while holding a lock on the dataset row
  (SELECT ... FOR UPDATE), so two workflows can never both create v3.
"""

import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Dataset, DatasetVersion
from app.repositories.tenant import DatasetVersionRepository, TenantContext
from app.services.storage import dataset_prefix, get_storage
from app.services.tabular_io import (StreamStats, file_stats, is_parquet, parquet_shape_and_schema, read_table,
                                     replace_with_retry, schema_of)


SCHEMA_SAMPLE_ROWS = 1000


def path_of(version: DatasetVersion) -> Path:
    return get_storage().path(version.storage_key)


def read(version: DatasetVersion, nrows: int | None = None) -> pd.DataFrame:
    return read_table(path_of(version), encoding=version.encoding, nrows=nrows)


def create_original(
    db: Session,
    ctx: TenantContext,
    dataset: Dataset,
    *,
    key: str,
    stats: StreamStats,
    encoding: str | None,
    sample: pd.DataFrame,
    fmt: str = "csv",
    rows: int | None = None,
) -> DatasetVersion:
    """Upload -> v1. The exact row count is filled in by EDA (a 500 MB CSV is not counted during upload)."""
    version = DatasetVersion(
        dataset_id=dataset.id,
        version=1,
        source="upload",
        label="original",
        storage_key=key,
        format=fmt,
        encoding=encoding,
        size_bytes=stats.size,
        sha256=stats.sha256,
        rows=rows,
        columns=int(sample.shape[1]),
        schema=schema_of(sample),
        created_by=ctx.user.id,
    )
    return DatasetVersionRepository(db, ctx).add(version)


def register_output(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    parent: DatasetVersion,
    path: Path,
    label: str,
    workflow_id: uuid.UUID,
    user_id: uuid.UUID | None,
) -> DatasetVersion:
    """Output file of a pipeline stage -> a new version (the file stays where it is)."""

    dataset = db.scalar(select(Dataset).where(Dataset.id == dataset_id).with_for_update())
    number = dataset.latest_version + 1

    stats = file_stats(path)
    if is_parquet(path):
        rows, columns, schema = parquet_shape_and_schema(path)
        fmt, encoding = "parquet", None
    else:  # CSV fallback from Parquet (write_table always writes utf-8)
        df = read_table(path, encoding="utf-8")
        rows, columns, schema = len(df), df.shape[1], schema_of(df)
        fmt, encoding = "csv", "utf-8"

    version = DatasetVersion(
        organization_id=dataset.organization_id,
        dataset_id=dataset.id,
        version=number,
        parent_version_id=parent.id,
        created_by_workflow_id=workflow_id,
        created_by=user_id,
        source="workflow",
        label=label,
        storage_key=get_storage().key_of(path),
        format=fmt,
        encoding=encoding,
        size_bytes=stats.size,
        sha256=stats.sha256,
        rows=rows,
        columns=columns,
        schema=schema,
    )
    dataset.latest_version = number
    db.add(version)
    db.flush()
    return version


def ensure_schema(version: DatasetVersion) -> list[dict]:
    """A v1 migrated from Phase 1 has a NULL schema: fill it in the first time it is needed."""
    if version.schema is None:
        sample = read(version, nrows=SCHEMA_SAMPLE_ROWS)
        version.schema = schema_of(sample)
        version.columns = int(sample.shape[1])
    return version.schema


def column_names(version: DatasetVersion) -> list[str]:
    return [c["name"] for c in ensure_schema(version)]


def diff(a: DatasetVersion, b: DatasetVersion) -> dict:
    """Schema and size difference between two versions (data is not compared row by row)."""
    a_cols = {c["name"]: c["dtype"] for c in ensure_schema(a)}
    b_cols = {c["name"]: c["dtype"] for c in ensure_schema(b)}

    return {
        "a": a.version,
        "b": b.version,
        "added_columns": [c for c in b_cols if c not in a_cols],
        "removed_columns": [c for c in a_cols if c not in b_cols],
        "type_changes": [
            {"column": c, "from": a_cols[c], "to": b_cols[c]}
            for c in a_cols if c in b_cols and a_cols[c] != b_cols[c]
        ],
        "rows": {"a": a.rows, "b": b.rows,
                 "change": (b.rows - a.rows) if a.rows is not None and b.rows is not None else None},
        "columns": {"a": len(a_cols), "b": len(b_cols)},
        "size_bytes": {"a": a.size_bytes, "b": b.size_bytes},
        "same_content": bool(a.sha256 and a.sha256 == b.sha256),
    }


def export_path(dataset: Dataset, version: DatasetVersion, fmt: str) -> Path:
    """
    File to download. In the version's own format it is the version file itself; otherwise it is
    converted once and cached at {dataset}/exports/v{n}.{fmt} (versions are immutable, so the
    cache never goes stale).
    """
    if fmt not in ("csv", "parquet"):
        raise ValueError(f"Unsupported format '{fmt}'")
    if fmt == version.format:
        return path_of(version)

    storage = get_storage()
    target = storage.path(f"{dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id)}"
                          f"/exports/v{version.version}.{fmt}")
    if target.exists():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".{uuid.uuid4().hex}.part")
    try:
        df = read(version)
        if fmt == "csv":
            df.to_csv(tmp, index=False, encoding="utf-8")
        else:
            df.to_parquet(tmp, index=False, engine="pyarrow")
        replace_with_retry(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target
