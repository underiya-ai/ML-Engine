"""Dataset upload / delete / preview, on tenant-scoped storage and versions."""

import logging
import re
import uuid
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest, Conflict, NotFound, QuotaExceeded
from app.core.json_utils import to_jsonable
from app.models import Dataset, DatasetVersion, Job, Workflow
from app.repositories.tenant import DatasetRepository, DatasetVersionRepository, TenantContext
from app.services import audit, image_zip, malware, usage, versions
from app.services.storage import dataset_prefix, get_storage, workflow_prefix
from app.services.tabular_io import choose_encoding, file_stats, read_table


logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".csv", ".zip"}
ORIGINAL_FILE = "original.csv"
ORIGINAL_ZIP = "original.zip"
IMAGE_MANIFEST = "images.parquet"
VALIDATION_ROWS = 1000


def _clean_display_name(filename: str) -> str:
    name = Path(filename or "").name.strip()
    if not name:
        raise BadRequest("File name is missing")
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise BadRequest("Only CSV files, or a ZIP of images, are allowed", code="unsupported_file_type")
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
    is_zip = Path(display_name).suffix.lower() == ".zip"
    key = f"{prefix}/{ORIGINAL_ZIP if is_zip else ORIGINAL_FILE}"

    settings = get_settings()
    limit_mb = settings.image_zip_max_upload_mb if is_zip else settings.max_upload_mb   # Phase 7e3: bigger image ZIPs
    max_bytes = usage.upload_allowance(db, ctx.organization_id, limit_mb * 1024 * 1024)
    try:
        stats = storage.save_stream(key, stream, max_bytes)
    except BadRequest as e:
        storage.delete_prefix(prefix)
        if e.code == "file_too_large" and max_bytes < limit_mb * 1024 * 1024:
            raise QuotaExceeded("Not enough storage left for this file in your organization. Delete datasets or "
                                "models you no longer need, or ask the platform admin for more space.") from e
        raise
    uploaded_bytes = stats.size
    try:  # Phase 9: Microsoft Defender looks at the file before anything reads it
        scan = malware.scan(storage.path(key))
    except malware.MalwareFound:
        storage.delete_prefix(prefix)
        audit.record(db, "dataset.malware_refused", user_id=ctx.user.id, organization_id=ctx.organization_id,
                     details={"name": display_name, "size_bytes": stats.size, "sha256": stats.sha256}, ip=ip)
        db.commit()
        raise
    except malware.ScanUnavailable:
        storage.delete_prefix(prefix)
        raise

    images_report = None
    try:
        path = storage.path(key)
        if is_zip:  # Phase 7e: the ZIP stays as uploaded; version 1 is the manifest of its images
            manifest, images_report = image_zip.extract(path, prefix, storage)
            key = f"{prefix}/{IMAGE_MANIFEST}"
            manifest.to_parquet(storage.path(key), index=False, engine="pyarrow")
            stats, encoding, sample = file_stats(storage.path(key)), None, manifest
        else:
            encoding = choose_encoding(path, stats)
            sample = _read_sample(path, encoding)
    except BadRequest:
        storage.delete_prefix(prefix)
        raise
    except Exception:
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
            size_bytes=uploaded_bytes,
            columns=int(sample.shape[1]),
            latest_version=1,
            created_by=ctx.user.id,
        )
    )
    version = versions.create_original(db, ctx, dataset, key=key, stats=stats, encoding=encoding, sample=sample,
                                       fmt="parquet" if is_zip else "csv", rows=len(sample) if is_zip else None)
    if is_zip:
        dataset.rows = len(sample)
    duplicate = DatasetVersionRepository(db, ctx).find_by_sha256_in_workspace(stats.sha256, dataset.id)

    audit.record(db, "dataset.upload", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="dataset", resource_id=dataset.id,
                 details={"name": display_name, "size_bytes": uploaded_bytes, "sha256": stats.sha256,
                          "malware_scan": scan.status,
                          "encoding": encoding, "duplicate_of": str(duplicate.id) if duplicate else None,
                          **({"images": images_report} if images_report else {})},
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


def image_path(dataset: Dataset, version: DatasetVersion, row: int) -> Path:
    """The file of one image of an image dataset version (row = 0-based manifest row)."""
    if version.format != "parquet":
        raise NotFound("Image")
    import pyarrow.parquet as pq

    path = versions.path_of(version)
    try:
        table = pq.read_table(path, columns=["image"])
    except (KeyError, ValueError, OSError):
        raise NotFound("Image")
    if not 0 <= row < table.num_rows:
        raise NotFound("Image")
    key = str(table.column("image")[row].as_py() or "")
    prefix = re.escape(dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id))
    folder = re.escape(image_zip.IMAGES_FOLDER)
    # only this dataset's own images: the upload's, or a run's resized copies (Phase 7e3), never another file
    if not re.fullmatch(rf"{prefix}/(workflows/[0-9a-f-]{{36}}/)?{folder}/[0-9]+\.[a-z]+", key) or ".." in key:
        raise NotFound("Image")
    file = get_storage().path(key)
    if not file.is_file():
        raise NotFound("Image")
    return file


def thumbnail(dataset: Dataset, version: DatasetVersion, row: int, size: int) -> bytes:
    from app.ml.vision import images

    try:
        return images.thumbnail(image_path(dataset, version, row), size)
    except images.BadImage as exc:
        raise BadRequest(f"This image cannot be shown: {exc}", code="broken_image")

