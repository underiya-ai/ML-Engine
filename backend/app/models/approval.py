import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, String, Text, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin


APPROVAL_KINDS = ("review", "cleaning_plan", "encoding_plan", "scaling_plan", "training_plan",
                  "ts_review", "ts_cleaning_plan", "ts_training_plan",
                  "anomaly_review", "anomaly_prep_plan", "anomaly_training_plan", "anomaly_threshold",
                  "nlp_review", "nlp_prep_plan", "nlp_labeling", "nlp_training_plan", "nlp_topics",
                  "graph_review", "graph_prep_plan", "graph_training_plan", "graph_communities",
                  "vision_review", "vision_prepare_plan", "vision_training_plan", "vision_clusters")
APPROVAL_STATUSES = ("pending", "approved", "rejected", "cancelled", "expired")


class ApprovalRequest(IdMixin, Base):
    """
    One human decision point of a workflow (one LangGraph interrupt).
    payload = what was asked; decision = what was actually applied (after edits and validation).
    """

    __tablename__ = "approval_requests"
    __table_args__ = (
        CheckConstraint(f"kind IN {APPROVAL_KINDS}", name="kind_valid"),
        CheckConstraint(f"status IN {APPROVAL_STATUSES}", name="status_valid"),
        Index("ix_approval_requests_workspace_status", "workspace_id", "status", "requested_at"),
        # At most one open question per workflow
        Index("uq_approval_requests_one_pending", "workflow_id", unique=True,
              postgresql_where=text("status = 'pending'")),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspaces.id", ondelete="CASCADE"))
    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"), index=True)

    kind: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20), default="pending")
    interrupt_id: Mapped[str] = mapped_column(String(64), unique=True)

    payload: Mapped[dict] = mapped_column(JSONB)
    decision: Mapped[dict | None] = mapped_column(JSONB)
    edited: Mapped[bool] = mapped_column(Boolean, default=False)
    comment: Mapped[str | None] = mapped_column(Text)

    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
