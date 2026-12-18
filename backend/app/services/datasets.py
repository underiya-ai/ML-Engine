"""Dataset upload + EDA / insights / profile report, sab tenant-scoped storage pe."""

import logging
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest
from app.core.json_utils import to_jsonable
from app.models import Dataset
from app.repositories.tenant import DatasetRepository, TenantContext
from app.services import audit
from app.services.storage import dataset_prefix, get_storage


logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".csv"}
ORIGINAL_FILE = "original.csv"


def _clean_display_name(filename: str) -> str:
    name = Path(filename or "").name.strip()
    if not name:
        raise BadRequest("File name is missing")
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise BadRequest("Only CSV files are allowed", code="unsupported_file_type")
    return name[:255]


def _validate_csv(path: Path) -> int:
    """File sach me CSV hai? Header + kuch rows parse karke dekho. Column count return."""
    try:
        sample = pd.read_csv(path, nrows=50)
    except Exception as e:
        raise BadRequest(f"Could not read the file as CSV: {e}", code="invalid_csv")
    if sample.shape[1] == 0:
        raise BadRequest("The CSV has no columns", code="invalid_csv")
    return int(sample.shape[1])


def upload(
    db: Session,
    ctx: TenantContext,
    *,
    filename: str,
    stream: BinaryIO,
    project_id: uuid.UUID | None,
    ip: str | None,
) -> Dataset:

    display_name = _clean_display_name(filename)
    storage = get_storage()
    dataset_id = uuid.uuid4()
    prefix = dataset_prefix(ctx.organization_id, ctx.workspace_id, dataset_id)
    key = f"{prefix}/{ORIGINAL_FILE}"

    size = storage.save_stream(key, stream, get_settings().max_upload_mb * 1024 * 1024)

    try:
        columns = _validate_csv(storage.path(key))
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
            size_bytes=size,
            columns=columns,
            created_by=ctx.user.id,
        )
    )
    audit.record(db, "dataset.upload", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="dataset", resource_id=dataset.id,
                 details={"name": display_name, "size_bytes": size}, ip=ip)
    return dataset


def file_path(dataset: Dataset) -> Path:
    return get_storage().path(dataset.storage_key)


def delete(db: Session, ctx: TenantContext, dataset: Dataset, ip: str | None) -> None:
    prefix = dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id)
    DatasetRepository(db, ctx).delete(dataset)
    audit.record(db, "dataset.delete", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="dataset", resource_id=dataset.id, details={"name": dataset.name}, ip=ip)
    db.flush()
    get_storage().delete_prefix(prefix)


def preview(dataset: Dataset, rows: int) -> dict:
    df = pd.read_csv(file_path(dataset), nrows=rows)
    return {
        "columns": df.columns.tolist(),
        "rows": to_jsonable(df.astype(object).where(df.notna(), None).values.tolist()),
    }


# ---------------------------------------------------------------------------
# Caches: original file kabhi badalti nahi, isliye dataset id se cache karna safe hai
# ---------------------------------------------------------------------------

class _LRU:
    def __init__(self, size: int):
        self.size = size
        self.data: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        return None

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


_eda_cache = _LRU(32)
_insights_cache = _LRU(32)


def eda(db: Session, dataset: Dataset, target: str | None) -> dict:
    from app.services.eda import run_eda

    key = (dataset.id, target)
    result = _eda_cache.get(key)
    if result is None:
        try:
            result = run_eda(str(file_path(dataset)), target)
        except ValueError as e:
            raise BadRequest(str(e))
        _eda_cache.put(key, result)

    # Exact shape EDA se pata chalti hai -> DB me save
    overview = result["overview"]
    if dataset.rows != overview["rows"]:
        dataset.rows = overview["rows"]
        dataset.columns = overview["columns"]

    return result


def insights(dataset: Dataset, refresh: bool) -> dict:
    from app.agents.summary_agent import summary_agent
    from app.services.profile_extractor import extract_profile_data

    cached = None if refresh else _insights_cache.get(dataset.id)
    if cached is not None:
        return cached

    profile = extract_profile_data(str(file_path(dataset)))
    summary = summary_agent({"profile_state": profile})["summary_state"]
    result = {"profile": profile, "summary": summary}
    _insights_cache.put(dataset.id, result)
    return result


def profile_report(dataset: Dataset, refresh: bool) -> Path:
    from app.services.profile_report import generate_profile_report

    report = file_path(dataset).parent / "profile_report.html"
    if refresh or not report.exists():
        generate_profile_report(str(file_path(dataset)), report, title=dataset.name)
    return report
