"""
Usage limits per organization (Phase 9): storage, workflow runs per day, API key calls.
Running jobs per organization are limited in the queue itself (app/jobs/queue.py).

Every count comes from the database, so a restart never resets a limit. 0 = no limit.
"""

import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import QuotaExceeded, TooManyRequests
from app.models import ApiKey, Dataset, DatasetVersion, Job, ModelVersion, PredictionRequest, Workflow


GB = 1024 ** 3
MB = 1024 ** 2


def _now() -> datetime:
    return datetime.now(timezone.utc)


def storage_bytes(db: Session, org_id: uuid.UUID) -> int:
    """
    Files this organization keeps: uploads, derived versions and model files. An image ZIP
    counts twice (the ZIP and its extracted images).
    """
    uploads = db.scalar(select(func.coalesce(func.sum(Dataset.size_bytes), 0)).where(Dataset.organization_id == org_id))
    zips = db.scalar(select(func.coalesce(func.sum(Dataset.size_bytes), 0)).where(
        Dataset.organization_id == org_id, func.lower(Dataset.original_filename).like("%.zip")))
    derived = db.scalar(select(func.coalesce(func.sum(DatasetVersion.size_bytes), 0)).where(
        DatasetVersion.organization_id == org_id, DatasetVersion.version > 1))
    models = db.scalar(select(func.coalesce(func.sum(ModelVersion.size_bytes), 0)).where(
        ModelVersion.organization_id == org_id))
    return int(uploads + zips + derived + models)


def storage_limit_bytes() -> int | None:
    limit = get_settings().org_storage_limit_gb
    return int(limit * GB) if limit and limit > 0 else None


def upload_allowance(db: Session, org_id: uuid.UUID, file_limit_bytes: int) -> int:
    """How many bytes the next upload may have: the file limit, or less when storage is nearly full."""
    limit = storage_limit_bytes()
    if limit is None:
        return file_limit_bytes
    left = limit - storage_bytes(db, org_id)
    if left <= MB:
        raise QuotaExceeded(f"Storage is full ({limit / GB:.1f} GB for this organization). Delete datasets or "
                            f"models you no longer need, or ask the platform admin for more space.",
                            details={"used_bytes": limit - left, "limit_bytes": limit})
    return min(file_limit_bytes, left)


def check_daily_runs(db: Session, org_id: uuid.UUID) -> None:
    limit = get_settings().org_max_runs_per_day
    if not limit or limit <= 0:
        return
    since = _now() - timedelta(days=1)
    used = db.scalar(select(func.count()).select_from(Workflow).where(
        Workflow.organization_id == org_id, Workflow.created_at >= since))
    if used >= limit:
        oldest = db.scalar(select(func.min(Workflow.created_at)).where(
            Workflow.organization_id == org_id, Workflow.created_at >= since))
        wait = int(((oldest or _now()) + timedelta(days=1) - _now()).total_seconds())
        raise TooManyRequests(f"Daily limit reached: {limit} runs in 24 hours for this organization. "
                              f"Try again in {max(1, wait // 3600)} hour(s).", code="daily_run_limit",
                              retry_after=wait, details={"used": used, "limit": limit})


def check_api_key(db: Session, key: ApiKey) -> None:
    """Calls per minute and per day for one API key (requests, not rows)."""
    settings = get_settings()
    now = _now()
    for limit, window, label in ((settings.api_key_per_minute, timedelta(minutes=1), "minute"),
                                 (settings.api_key_per_day, timedelta(days=1), "day")):
        if not limit or limit <= 0:
            continue
        since = now - window
        used = db.scalar(select(func.count()).select_from(PredictionRequest).where(
            PredictionRequest.api_key_id == key.id, PredictionRequest.created_at >= since))
        if used >= limit:
            oldest = db.scalar(select(func.min(PredictionRequest.created_at)).where(
                PredictionRequest.api_key_id == key.id, PredictionRequest.created_at >= since))
            wait = int(((oldest or now) + window - now).total_seconds()) + 1
            raise TooManyRequests(f"This API key made {limit} calls in the last {label}; slow down and retry "
                                  f"after {wait} s.", code="api_key_rate_limit", retry_after=wait,
                                  details={"limit": limit, "per": label})


def summary(db: Session, org_id: uuid.UUID) -> dict:
    settings = get_settings()
    since = _now() - timedelta(days=1)
    runs = db.scalar(select(func.count()).select_from(Workflow).where(
        Workflow.organization_id == org_id, Workflow.created_at >= since))
    running = db.scalar(select(func.count()).select_from(Job).where(
        Job.organization_id == org_id, Job.kind == "workflow_run", Job.status == "running"))
    queued = db.scalar(select(func.count()).select_from(Job).where(
        Job.organization_id == org_id, Job.kind == "workflow_run", Job.status == "queued"))
    predictions = db.scalar(select(func.count()).select_from(PredictionRequest).where(
        PredictionRequest.organization_id == org_id, PredictionRequest.created_at >= since))
    return {
        "storage": {"used_bytes": storage_bytes(db, org_id), "limit_bytes": storage_limit_bytes()},
        "runs_today": {"used": runs, "limit": settings.org_max_runs_per_day or None},
        "jobs": {"running": running, "queued": queued, "limit": settings.org_max_running_jobs or None},
        "predictions_today": predictions,
        "api_key_limits": {"per_minute": settings.api_key_per_minute or None,
                           "per_day": settings.api_key_per_day or None},
    }
