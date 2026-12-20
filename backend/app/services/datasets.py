"""Dataset upload / delete / preview, on tenant-scoped storage and versions."""

import logging
import uuid
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest, Conflict, NotFound
from app.core.json_utils import to_jsonable
from app.models import Dataset, DatasetVersion, Job, Workflow
from app.repositories.tenant import DatasetRepository, DatasetVersionRepository, TenantContext
from app.services import audit, versions
from app.services.storage import dataset_prefix, get_storage, workflow_prefix
from app.services.tabular_io import choose_encoding, read_table


logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".csv"}
ORIGINAL_FILE = "original.csv"
VALIDATION_ROWS = 1000


def _clean_display_name(filename: str) -> str:
    name = Path(filename or "").name.strip()
    if not name:
        raise BadRequest("File name is missing")
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise BadRequest("Only CSV files are allowed", code="unsupported_file_type")
    return name[:255]


def _read_sample(path: Path, encoding: str) -> pd.DataFrame:
    """Is the file really a CSV? Parse the header and some rows to find out."""
    try:
        sample = read_table(path, encoding=encoding, nrows=VALIDATION_ROWS)
    except Exception as e:
        raise BadRequest(f"Could not read the file as CSV: {e}", code="invalid_csv")
    if sample.shape[1] == 0:
        raise BadRequest("The CSV has no columns", code="invalid_csv")
    return sample


def upload(
    db: Session,
    ctx: TenantContext,
    *,
    filename: str,
    stream: BinaryIO,
    project_id: uuid.UUID | None,
    ip: str | None,
) -> tuple[Dataset, DatasetVersion, DatasetVersion | None]:
    """(dataset, v1, duplicate_of) -- duplicate_of is a version with the same file (SHA-256) in this workspace."""

    display_name = _clean_display_name(filename)
    storage = get_storage()
    dataset_id = uuid.uuid4()
    prefix = dataset_prefix(ctx.organization_id, ctx.workspace_id, dataset_id)
    key = f"{prefix}/{ORIGINAL_FILE}"

    stats = storage.save_stream(key, stream, get_settings().max_upload_mb * 1024 * 1024)

    try:
        path = storage.path(key)
        encoding = choose_encoding(path, stats)
        sample = _read_sample(path, encoding)
    except BadRequest:
        storage.delete_prefix(prefix)
        raise

    dataset = DatasetRepository(db, ctx).add(
        Dataset(
            id=dataset_id,
            workspace_id=ctx.workspace_id,
            project_id=project_id,
            name=display_name,
            original_filename=display_name,
            storage_key=key,
            size_bytes=stats.size,
            columns=int(sample.shape[1]),
            latest_version=1,
            created_by=ctx.user.id,
        )
    )
    version = versions.create_original(db, ctx, dataset, key=key, stats=stats, encoding=encoding, sample=sample)
    duplicate = DatasetVersionRepository(db, ctx).find_by_sha256_in_workspace(stats.sha256, dataset.id)

    audit.record(db, "dataset.upload", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="dataset", resource_id=dataset.id,
                 details={"name": display_name, "size_bytes": stats.size, "sha256": stats.sha256,
                          "encoding": encoding, "duplicate_of": str(duplicate.id) if duplicate else None},
                 ip=ip)
    return dataset, version, duplicate


def get_version(db: Session, ctx: TenantContext, dataset: Dataset, number: int | None) -> DatasetVersion:
    """number None -> latest version."""
    version = DatasetVersionRepository(db, ctx).get_by_number(dataset.id, number or dataset.latest_version)
    if version is None:
        raise NotFound("Dataset version")
    return version


def delete(db: Session, ctx: TenantContext, dataset: Dataset, ip: str | None) -> None:
    busy = db.scalar(select(Job.id).join(Workflow, Workflow.id == Job.workflow_id)
                     .where(Workflow.dataset_id == dataset.id, Job.status.in_(("queued", "running"))).limit(1))
    if busy:
        raise Conflict("A pipeline on this dataset is still running. Stop it first, then delete the dataset.",
                       code="dataset_in_use")
    # Phase 1 workflows kept their files under the workflows/ prefix: clean those up too
    legacy_workflow_ids = db.scalars(select(Workflow.id).where(Workflow.dataset_id == dataset.id)).all()

    prefix = dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id)
    DatasetRepository(db, ctx).delete(dataset)
    audit.record(db, "dataset.delete", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="dataset", resource_id=dataset.id, details={"name": dataset.name}, ip=ip)
    db.flush()

    storage = get_storage()
    storage.delete_prefix(prefix)
    for workflow_id in legacy_workflow_ids:
        try:
            storage.delete_prefix(workflow_prefix(dataset.organization_id, dataset.workspace_id, workflow_id))
        except PermissionError:  # Windows: the file is open; the DB rows are gone, files can be removed later
            logger.warning("Could not delete files of workflow %s", workflow_id)


def preview(version: DatasetVersion, rows: int) -> dict:
    df = versions.read(version, nrows=rows)
    return {
        "version": version.version,
        "columns": df.columns.tolist(),
        "rows": to_jsonable(df.astype(object).where(df.notna(), None).values.tolist()),
    }
