import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin


AGENT_RUN_STATUSES = ("running", "succeeded", "failed")
# llm = validated LLM answer, rules = deterministic by design, fallback = LLM unavailable or invalid,
# human = an approval gate (the user's decision)
AGENT_RUN_SOURCES = ("llm", "rules", "fallback", "human")


class AgentRun(IdMixin, Base):
    """
    One execution of one agent inside a workflow. A retry or a resume adds a new row,
    so the table is the real history the UI timeline is built from.
    """

    __tablename__ = "agent_runs"
    __table_args__ = (
        CheckConstraint(f"status IN {AGENT_RUN_STATUSES}", name="status_valid"),
        CheckConstraint(f"source IS NULL OR source IN {AGENT_RUN_SOURCES}", name="source_valid"),
        Index("ix_agent_runs_workflow_started", "workflow_id", "started_at"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workflow_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="CASCADE"))

    agent: Mapped[str] = mapped_column(String(80))
    agent_version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="running")
    source: Mapped[str | None] = mapped_column(String(20))
    provider: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(120))
    attempts: Mapped[int] = mapped_column(Integer, default=0)

    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[int | None] = mapped_column(Integer)

    output: Mapped[dict | None] = mapped_column(JSONB)
    rejected: Mapped[list | None] = mapped_column(JSONB)   # [{"item", "reason"}] dropped by validation
    fallback_reason: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
