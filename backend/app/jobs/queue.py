"""
Postgres job queue.

- enqueue: one active job per workflow (partial unique index), so two workers never run
  the same graph thread.
- claim: SELECT ... FOR UPDATE SKIP LOCKED, so workers never take the same job.
- heartbeat: a thread refreshes heartbeat_at while the job runs and picks up Stop requests.
- requeue_stale: a job whose heartbeat stopped (worker killed, machine rebooted) goes back
  to the queue, or fails after max_attempts. The graph continues from its checkpoint.
"""

import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.jobs import signals
from app.models import Job, Workflow


logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def active_job(db: Session, workflow_id) -> Job | None:
    return db.scalar(select(Job).where(Job.workflow_id == workflow_id, Job.status.in_(("queued", "running"))))


def latest_job(db: Session, workflow_id) -> Job | None:
    return db.scalar(select(Job).where(Job.workflow_id == workflow_id).order_by(Job.created_at.desc()).limit(1))


def enqueue(db: Session, workflow: Workflow, payload: dict, kind: str = "workflow_run") -> Job:
    """Adds the job in the caller's transaction (committed together with the workflow change)."""
    job = Job(organization_id=workflow.organization_id, workflow_id=workflow.id, kind=kind, payload=payload,
              status="queued", run_after=_now())
    db.add(job)
    db.flush()
    return job


def claim(db: Session, worker_id: str, job_id: uuid.UUID | None = None) -> Job | None:
    """Take the oldest runnable job (or a specific one). Commits; returns the claimed job."""
    stmt = (select(Job.id).where(Job.status == "queued", Job.run_after <= _now())
            .order_by(Job.created_at).limit(1).with_for_update(skip_locked=True))
    if job_id is not None:
        stmt = stmt.where(Job.id == job_id)
    picked = db.scalar(stmt)
    if picked is None:
        db.rollback()
        return None
    now = _now()
    db.execute(update(Job).where(Job.id == picked).values(
        status="running", locked_by=worker_id, heartbeat_at=now, started_at=now, attempts=Job.attempts + 1))
    db.commit()
    return db.get(Job, picked)


def finish(job_id: uuid.UUID, status: str, error: str | None = None) -> None:
    with get_sessionmaker()() as db:
        db.execute(update(Job).where(Job.id == job_id).values(
            status=status, error=(error or None) and error[:4000], finished_at=_now(), locked_by=None))
        db.commit()


def release(job_id: uuid.UUID) -> None:
    """Worker shutdown: the job goes back to the queue (the attempt does not count)."""
    with get_sessionmaker()() as db:
        db.execute(update(Job).where(Job.id == job_id).values(
            status="queued", locked_by=None, heartbeat_at=None, attempts=Job.attempts - 1))
        db.commit()


def requeue_stale(db: Session) -> list[uuid.UUID]:
    """Jobs whose worker stopped sending heartbeats. Returns the workflow ids that were failed."""
    settings = get_settings()
    limit = _now() - timedelta(seconds=settings.job_stale_seconds)
    stale = db.scalars(select(Job).where(Job.status == "running", Job.heartbeat_at < limit)
                       .with_for_update(skip_locked=True)).all()
    failed = []
    for job in stale:
        if job.attempts >= job.max_attempts:
            job.status, job.finished_at = "failed", _now()
            job.error = f"Worker stopped {job.attempts} times while running this job"
            if job.workflow_id:
                failed.append(job.workflow_id)
        else:
            logger.warning("Requeueing job %s (worker %s stopped sending heartbeats)", job.id, job.locked_by)
            job.status, job.locked_by, job.heartbeat_at = "queued", None, None
    db.commit()
    return failed


class Heartbeat:
    """Background thread: refreshes heartbeat_at and turns a Stop request into a signal."""

    def __init__(self, job: Job):
        self.job_id = job.id
        self.workflow_id = job.workflow_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"heartbeat-{job.id}", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)

    def beat(self) -> None:
        with get_sessionmaker()() as db:
            cancel = db.execute(
                update(Job).where(Job.id == self.job_id).values(heartbeat_at=_now()).returning(Job.cancel_requested)
            ).scalar()
            db.commit()
        if cancel and self.workflow_id:
            signals.request_cancel(self.workflow_id)

    def _loop(self) -> None:
        interval = get_settings().job_heartbeat_seconds
        while not self._stop.wait(interval):
            try:
                self.beat()
            except Exception:
                logger.exception("Heartbeat failed for job %s", self.job_id)


def wake_workers(db: Session) -> None:
    """Optional fast path: workers LISTEN on this channel instead of waiting for the next poll."""
    db.execute(text("NOTIFY aml_jobs"))
