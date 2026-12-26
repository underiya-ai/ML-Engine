import uuid
from datetime import datetime

from sqlalchemy import (CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, Uuid, text)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin


MODEL_STAGES = ("none", "staging", "production", "archived")
PREDICTION_SOURCES = ("user", "api_key")


class RegisteredModel(IdMixin, TimestampMixin, Base):
    """A named model in a workspace; its versions come from trained workflow candidates."""

    __tablename__ = "registered_models"
    __table_args__ = (UniqueConstraint("workspace_id", "name", name="uq_registered_models_workspace_name"),)

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(Text)
    problem_type: Mapped[str] = mapped_column(String(30))
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))


class ModelVersion(IdMixin, TimestampMixin, Base):
    """
    One immutable model file in the registry. The file is a copy (the workflow may be deleted)
    and its SHA-256 is checked before every load: joblib files are pickles, so only our own,
    unmodified files are ever loaded.
    """

    __tablename__ = "model_versions"
    __table_args__ = (
        CheckConstraint(f"stage IN {MODEL_STAGES}", name="stage_valid"),
        UniqueConstraint("model_id", "version", name="uq_model_versions_model_version"),
        # at most one production version per model
        Index("uq_model_versions_one_production", "model_id", unique=True,
              postgresql_where=text("stage = 'production'")),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("registered_models.id", ondelete="CASCADE"),
                                                index=True)
    version: Mapped[int] = mapped_column(Integer)
    workflow_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("workflows.id", ondelete="SET NULL"))
    algorithm: Mapped[str] = mapped_column(String(60))
    artifact_key: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    metric: Mapped[str | None] = mapped_column(String(40))
    cv_mean: Mapped[float | None] = mapped_column(Float)
    cv_std: Mapped[float | None] = mapped_column(Float)
    test_metrics: Mapped[dict | None] = mapped_column(JSONB)
    signature: Mapped[dict] = mapped_column(JSONB)        # input schema, target, classes, problem type
    library_versions: Mapped[dict] = mapped_column(JSONB)
    training_info: Mapped[dict | None] = mapped_column(JSONB)  # dataset, notes, params
    stage: Mapped[str] = mapped_column(String(20), default="none", server_default="none")
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))


class ApiKey(IdMixin, TimestampMixin, Base):
    """Workspace key for external callers. Only the SHA-256 of the key is stored; the key is shown once."""

    __tablename__ = "api_keys"

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    # None: every model of the workspace. Set: this model only (deleted with the model)
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("registered_models.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    prefix: Mapped[str] = mapped_column(String(16))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    scopes: Mapped[list] = mapped_column(JSONB)
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PredictionRequest(IdMixin, TimestampMixin, Base):
    """One inference call: counts and latency only, never the input data (monitoring/billing later)."""

    __tablename__ = "prediction_requests"
    __table_args__ = (CheckConstraint(f"source IN {PREDICTION_SOURCES}", name="source_valid"),)

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("model_versions.id", ondelete="CASCADE"), index=True
    )
    source: Mapped[str] = mapped_column(String(20))
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("api_keys.id", ondelete="SET NULL"))
    rows: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    batch: Mapped[bool] = mapped_column(default=False, server_default="false")


class PredictionSample(IdMixin, TimestampMixin, Base):
    """
    One input row sent to a model, kept only when the workspace allows it (log_prediction_inputs),
    and only the newest PREDICTION_SAMPLE_ROWS per model: the 'current' data of a drift report.
    """

    __tablename__ = "prediction_samples"

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("registered_models.id", ondelete="CASCADE"), index=True
    )
    record: Mapped[dict] = mapped_column(JSONB)
