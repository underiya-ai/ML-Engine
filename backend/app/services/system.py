"""
System status for the platform admin (Phase 9): workers, the job queue, disk, the last backup,
the database size and each organization's usage. Read-only.
"""

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, get_settings
from app.models import Job, Organization, User, WorkerHeartbeat
from app.services import usage


ALIVE_SECONDS = 45
INSTALL_RECORD = BACKEND_DIR.parent / "deploy" / "windows" / "services" / "install.json"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _backup_dir() -> Path | None:
    configured = get_settings().backup_dir
    if configured:
        return Path(configured)
    try:
        folder = json.loads(INSTALL_RECORD.read_text(encoding="utf-8-sig")).get("backup_dir")
    except (OSError, ValueError):
        return None
    return Path(folder) if folder else None


def last_backup() -> dict:
    folder = _backup_dir()
    if folder is None:
        return {"configured": False}
    try:
        status = json.loads((folder / "last_backup.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"configured": True, "status": "never"}
    except (OSError, ValueError) as e:
        return {"configured": True, "status": "unreadable", "error": type(e).__name__}
    keep = {k: status.get(k) for k in ("status", "stamp", "finished_at", "dump_mb", "copied_files", "keep_days",
                                         "error")}
    return {"configured": True, **keep}


def workers(db: Session) -> list[dict]:
    now = _now()
    rows = db.scalars(select(WorkerHeartbeat).order_by(WorkerHeartbeat.worker_id)).all()
    return [{"worker_id": w.worker_id, "queue": w.queue, "started_at": w.started_at, "seen_at": w.seen_at,
             "alive": (now - w.seen_at).total_seconds() <= ALIVE_SECONDS, "job_id": w.job_id} for w in rows]


def queue_counts(db: Session) -> list[dict]:
    rows = db.execute(select(Job.queue, Job.kind, Job.status, func.count())
                      .where(Job.status.in_(("queued", "running")))
                      .group_by(Job.queue, Job.kind, Job.status)).all()
    return [{"queue": q, "kind": k, "status": s, "count": c} for q, k, s, c in rows]


def failed_today(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(Job).where(
        Job.status == "failed", Job.finished_at >= _now() - timedelta(days=1)))


def disk() -> dict:
    root = Path(get_settings().storage_root)
    root.mkdir(parents=True, exist_ok=True)
    total, used, free = shutil.disk_usage(root)
    return {"path": str(root.resolve()), "total_bytes": total, "free_bytes": free,
            "free_share": round(free / total, 4) if total else None}


def status(db: Session) -> dict:
    orgs = db.scalars(select(Organization).order_by(Organization.created_at)).all()
    return {
        "workers": workers(db),
        "queue": queue_counts(db),
        "failed_jobs_24h": failed_today(db),
        "disk": disk(),
        "backup": last_backup(),
        "database_bytes": db.scalar(text("SELECT pg_database_size(current_database())")),
        "accounts": {s: c for s, c in db.execute(select(User.approval_status, func.count())
                                                 .group_by(User.approval_status)).all()},
        "settings": {"signup_mode": get_settings().signup_mode, "malware_scan": get_settings().malware_scan,
                     "environment": get_settings().environment},
        "organizations": [{"id": o.id, "name": o.name, **usage.summary(db, o.id)} for o in orgs[:200]],
    }
