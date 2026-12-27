import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin


WORKFLOW_STATUSES = ("queued", "running", "awaiting_approval", "completed", "failed", "unsupported", "cancelled")
# tabular_prep = Phase 1-2 linear graph (legacy, kept so old runs can be viewed and resumed)
# ml_workflow  = Phase 3 orchestrator graph
WORKFLOW_TYPES = ("tabular_prep", "ml_workflow")
MODALITIES = ("tabular", "time_series", "anomaly", "text", "image", "graph")


class Workflow(IdMixin, TimestampMixin, Base):
    """id == LangGraph thread_id. The graph state lives in the Postgres checkpointer."""

    __tablename__ = "workflows"
    __table_args__ = (
        CheckConstraint(f"status IN {WORKFLOW_STATUSES}", name="status_valid"),
        CheckConstraint(f"type IN {WORKFLOW_TYPES}", name="type_valid"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    # A workflow always runs on one SPECIFIC version (reproducibility)
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )

    type: Mapped[str] = mapped_column(String(40), default="tabular_prep")
    status: Mapped[str] = mapped_column(String(30), default="running", index=True)
    current_step: Mapped[str | None] = mapped_column(String(80))
    error: Mapped[str | None] = mapped_column(Text)

    # Phase 3: set by the user at start / review, or proposed by the problem identification agent
    target_column: Mapped[str | None] = mapped_column(String(255))
    modality: Mapped[str | None] = mapped_column(String(30))
    routing: Mapped[dict | None] = mapped_column(JSONB)  # scores + evidence per modality
    retry_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # stage -> id of an existing version that this run produced again (same parent, same bytes)
    reused_versions: Mapped[dict | None] = mapped_column(JSONB)
    # Fix & retrain (fit check): parent run, model, direction, the answers to repeat, replay state
    replay: Mapped[dict | None] = mapped_column(JSONB)

    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
