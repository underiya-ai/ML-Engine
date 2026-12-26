import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Integer, String, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin

RUNNER_TASK_STATUSES = ("queued", "running", "done", "failed", "cancelled")


class ComputeRunner(IdMixin, TimestampMixin, Base):
    """
    A user's own computer that runs hyperparameter searches (Phase 10). Personal like a Kaggle
    connection: it only gets tasks of trainings its owner approved. Only the token's SHA-256 is stored.
    """

    __tablename__ = "compute_runners"

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    token_prefix: Mapped[str] = mapped_column(String(16))
    info: Mapped[dict] = mapped_column(JSONB, default=dict)      # CPU count, Python and library versions
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RunnerTask(IdMixin, TimestampMixin, Base):
    """One search for a runner: the spec and training rows go out, raw choices + CV scores come back."""

    __tablename__ = "runner_tasks"
    __table_args__ = (
        UniqueConstraint("workflow_id", "target", name="uq_runner_tasks_workflow_target"),
        CheckConstraint(f"status IN {RUNNER_TASK_STATUSES}", name="status_valid"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True)
    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    runner_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("compute_runners.id", ondelete="SET NULL"))
    target: Mapped[str] = mapped_column(String(40))              # tabular_search
    status: Mapped[str] = mapped_column(String(20), default="queued")
    spec: Mapped[dict] = mapped_column(JSONB)
    data_key: Mapped[str] = mapped_column(String(500))           # storage folder with train.parquet
    results: Mapped[list | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(String(1000))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
