import uuid
from datetime import datetime

from sqlalchemy import (BigInteger, Boolean, CheckConstraint, DateTime, ForeignKey, Identity, Index, Integer,
                        String, Text, Uuid, text)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin


JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
JOB_KINDS = ("workflow_run", "profile")
# remote: jobs that only wait for a remote GPU (Kaggle); a light worker takes them (Phase 9)
JOB_QUEUES = ("default", "remote")
EVENT_LEVELS = ("info", "progress", "warning", "error")


class Job(IdMixin, TimestampMixin, Base):
    """
    Durable background work (Postgres queue, no broker). Workers claim jobs with
    SELECT ... FOR UPDATE SKIP LOCKED and keep heartbeat_at fresh while they work;
    a job whose heartbeat stops is given to another worker.
    """

    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint(f"status IN {JOB_STATUSES}", name="status_valid"),
        CheckConstraint("kind IN (" + ", ".join(f"'{k}'" for k in JOB_KINDS) + ")", name="kind_valid"),
        CheckConstraint(f"queue IN {JOB_QUEUES}", name="queue_valid"),
        Index("ix_jobs_queue", "status", "run_after", "created_at"),
        # One active job per workflow: two workers never run the same graph thread
        Index("uq_jobs_one_active_per_workflow", "workflow_id", unique=True,
              postgresql_where=text("status IN ('queued', 'running')")),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workflow_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"),
                                                          index=True)
    kind: Mapped[str] = mapped_column(String(40))
    queue: Mapped[str] = mapped_column(String(20), default="default", server_default="default")
    # Lower runs first: quick profile jobs go before long training jobs
    priority: Mapped[int] = mapped_column(Integer, default=100, server_default="100")
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="queued")

    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, server_default="3")
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("now()"))
    locked_by: Mapped[str | None] = mapped_column(String(120))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)


class WorkflowEvent(Base):
    """Live log of a workflow (what the worker is doing right now). seq orders it and is the UI's cursor."""

    __tablename__ = "workflow_events"
    __table_args__ = (
        CheckConstraint(f"level IN {EVENT_LEVELS}", name="level_valid"),
        Index("ix_workflow_events_workflow_seq", "workflow_id", "seq"),
    )

    seq: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    organization_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("organizations.id", ondelete="CASCADE"))
    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"))
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("now()"))
    level: Mapped[str] = mapped_column(String(20), default="info")
    step: Mapped[str | None] = mapped_column(String(80))
    message: Mapped[str] = mapped_column(Text)
    data: Mapped[dict | None] = mapped_column(JSONB)


class WorkerHeartbeat(Base):
    """One row per running worker process, refreshed every few seconds (System page)."""

    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    queue: Mapped[str] = mapped_column(String(20))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    job_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
