import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin


CANDIDATE_STATUSES = ("pending", "training", "trained", "failed", "stopped")


class ModelCandidate(IdMixin, TimestampMixin, Base):
    """
    One algorithm in one workflow's training: the leaderboard row. Every number here
    comes from code (cross-validation / holdout), never from an LLM.
    """

    __tablename__ = "model_candidates"
    __table_args__ = (
        CheckConstraint(f"status IN {CANDIDATE_STATUSES}", name="status_valid"),
        UniqueConstraint("workflow_id", "algorithm", name="uq_model_candidates_workflow_algorithm"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"), index=True)
    algorithm: Mapped[str] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(20), default="pending")
    reason: Mapped[str | None] = mapped_column(Text)        # why stopped / failed

    metric: Mapped[str | None] = mapped_column(String(40))  # primary metric, higher is better after sign fix
    cv_mean: Mapped[float | None] = mapped_column(Float)
    cv_std: Mapped[float | None] = mapped_column(Float)
    baseline_score: Mapped[float | None] = mapped_column(Float)
    params: Mapped[dict | None] = mapped_column(JSONB)      # best hyperparameters
    trials: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    test_metrics: Mapped[dict | None] = mapped_column(JSONB)
    details: Mapped[dict | None] = mapped_column(JSONB)     # confusion matrix, importance, ...
    fit_seconds: Mapped[float | None] = mapped_column(Float)
    rank: Mapped[int | None] = mapped_column(Integer)
    artifact_key: Mapped[str | None] = mapped_column(String(512))
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
