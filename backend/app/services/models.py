"""
Leaderboard, trained model files and in-app notifications.

Every number here comes from the model_candidates table, written by the training and
evaluation nodes; nothing is computed or estimated for display.
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.errors import NotFound
from app.ml.metrics import LOWER_IS_BETTER
from app.ml.catalog import describe
from app.ml import hyperparams as HP
from app.models import ApprovalRequest, ModelCandidate, Notification, Workflow
from app.repositories.tenant import TenantContext
from app.services.storage import get_storage


def _sort_key(row: ModelCandidate):
    if row.rank is not None:
        return (0, row.rank, row.algorithm)
    if row.cv_mean is not None:
        lower = (row.metric or "") in LOWER_IS_BETTER
        return (1, row.cv_mean if lower else -row.cv_mean, row.algorithm)
    return (2, 0, row.algorithm)


def _public_details(details: dict | None) -> dict:
    """The remote GPU job's bookkeeping (refs in the approver's own account) stays on the server;
    only the result summary is shown."""
    out = dict(details or {})
    if isinstance(out.get("remote"), dict):
        result = out["remote"].get("result")
        job = out["remote"].get("job") or {}
        progress = ({"phase": job["phase"], "since": job.get("phase_at"), "started_at": job.get("started_at")}
                    if job.get("phase") and not result else None)
        where = out["remote"].get("where")      # Phase 10: kaggle_cpu (a tabular search)
        out["remote"] = {k: v for k, v in (("result", result), ("progress", progress), ("where", where)) if v}
    return out


TRAINING_GATES = ("training_plan", "ts_training_plan", "anomaly_training_plan", "nlp_training_plan",
                  "graph_training_plan", "vision_training_plan")


def _user_hyperparams(db: Session, workflow: Workflow) -> dict:
    """The hyperparameters the user set on the approved training plan (Phase 7H)."""
    approval = db.scalars(select(ApprovalRequest).where(
        ApprovalRequest.workflow_id == workflow.id, ApprovalRequest.kind.in_(TRAINING_GATES),
        ApprovalRequest.status == "approved").order_by(ApprovalRequest.decided_at.desc()).limit(1)).first()
    actions = ((approval.decision or {}).get("actions") if approval else None) or {}
    return actions.get("hyperparams") or {} if isinstance(actions, dict) else {}


def leaderboard(db: Session, workflow: Workflow) -> list[dict]:
    rows = db.scalars(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id)).all()
    chosen = _user_hyperparams(db, workflow)
    out = []
    for row in sorted(rows, key=_sort_key):
        label, family = describe(row.algorithm)
        out.append({
            "algorithm": row.algorithm, "label": label,
            "family": family, "status": row.status, "reason": row.reason,
            "metric": row.metric, "lower_is_better": (row.metric or "") in LOWER_IS_BETTER,
            "cv_mean": row.cv_mean, "cv_std": row.cv_std, "baseline_score": row.baseline_score,
            "params": row.params or {}, "params_source": HP.sources(chosen.get(row.algorithm), row.params or {}),
            "trials": row.trials, "fit_seconds": row.fit_seconds,
            "rank": row.rank, "test_metrics": row.test_metrics or {}, "details": _public_details(row.details),
            "download_available": bool(row.artifact_key), "updated_at": row.updated_at,
        })
    return out


def model_file(db: Session, workflow: Workflow, algorithm: str) -> Path:
    row = db.scalar(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id,
                                                 ModelCandidate.algorithm == algorithm))
    if row is None or not row.artifact_key:
        raise NotFound("Model")
    path = get_storage().path(row.artifact_key)
    if not path.exists():
        raise NotFound("Model")
    return path


def export_file(db: Session, workflow: Workflow, algorithm: str) -> tuple[Path, str]:
    """The notebook-ready ZIP of one leaderboard model (the server's own file, written by training)."""
    import joblib

    from app.services import model_export

    row = db.scalar(select(ModelCandidate).where(ModelCandidate.workflow_id == workflow.id,
                                                 ModelCandidate.algorithm == algorithm))
    path = model_file(db, workflow, algorithm)
    bundle = joblib.load(path)
    scores = {f"cv_{row.metric}": row.cv_mean, **{f"holdout_{k}": v for k, v in (row.test_metrics or {}).items()}}
    name = f"{algorithm}-{str(workflow.id)[:8]}"
    out = model_export.build(path, bundle, name=name, version=None, scores=scores)
    return out, f"{model_export.folder_name(name)}.zip"


def notifications(db: Session, ctx: TenantContext, unread_only: bool, limit: int) -> dict:
    base = select(Notification).where(Notification.user_id == ctx.user.id,
                                      Notification.organization_id == ctx.organization_id)
    query = base.where(Notification.read_at.is_(None)) if unread_only else base
    rows = db.scalars(query.order_by(Notification.created_at.desc()).limit(limit)).all()
    unread = db.scalar(select(func.count()).select_from(base.where(Notification.read_at.is_(None)).subquery()))
    return {"unread": unread, "items": [
        {"id": n.id, "kind": n.kind, "message": n.message, "workflow_id": n.workflow_id,
         "workspace_id": n.workspace_id, "created_at": n.created_at, "read_at": n.read_at} for n in rows]}


def mark_read(db: Session, ctx: TenantContext, ids: list[uuid.UUID] | None) -> int:
    stmt = update(Notification).where(Notification.user_id == ctx.user.id,
                                      Notification.organization_id == ctx.organization_id,
                                      Notification.read_at.is_(None))
    if ids:
        stmt = stmt.where(Notification.id.in_(ids))
    count = db.execute(stmt.values(read_at=datetime.now(timezone.utc))).rowcount
    db.commit()
    return count
