import uuid
from datetime import datetime

from sqlalchemy import (BigInteger, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, Uuid)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin


class Dataset(IdMixin, TimestampMixin, Base):
    """Logical dataset (for example "Titanic"). The data itself lives in DatasetVersion."""

    __tablename__ = "datasets"

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspaces.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("projects.id", ondelete="SET NULL"))

    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(String(500))  # key of v1 (the original); a UUID path on disk
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    rows: Mapped[int | None] = mapped_column(Integer)  # rows of the original (v1), exact once EDA has run
    columns: Mapped[int | None] = mapped_column(Integer)
    latest_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")

    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))


VERSION_SOURCES = ("upload", "workflow")
VERSION_FORMATS = ("csv", "parquet")


class DatasetVersion(IdMixin, TimestampMixin, Base):
    """
    An immutable data snapshot. Upload -> v1; every pipeline stage -> a new version.
    parent_version_id forms the lineage (v4 <- v3 <- v2 <- v1).
    """

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version", name="uq_dataset_versions_dataset_version"),
        CheckConstraint(f"source IN {VERSION_SOURCES}", name="source_valid"),
        CheckConstraint(f"format IN {VERSION_FORMATS}", name="format_valid"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    parent_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    # workflows.dataset_version_id also points at this table (a cycle) -> use_alter
    created_by_workflow_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workflows.id", ondelete="SET NULL", use_alter=True), index=True
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))

    source: Mapped[str] = mapped_column(String(20))
    label: Mapped[str] = mapped_column(String(40))  # original | cleaned | encoded | scaled
    storage_key: Mapped[str] = mapped_column(String(500))
    format: Mapped[str] = mapped_column(String(10))
    encoding: Mapped[str | None] = mapped_column(String(40))  # CSV only
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    rows: Mapped[int | None] = mapped_column(Integer)
    columns: Mapped[int | None] = mapped_column(Integer)
    schema: Mapped[list | None] = mapped_column(JSONB)  # [{"name", "dtype"}]


PROFILE_KINDS = ("eda", "quality", "insights", "report")
PROFILE_STATUSES = ("running", "completed", "failed")


class DatasetProfile(IdMixin, TimestampMixin, Base):
    """
    A saved analysis of one version. Versions are immutable, so the result stays valid
    until the analyzer code (analyzer_version) changes.
    target_column '' means no target (not NULL, which keeps the unique constraint simple).
    """

    __tablename__ = "dataset_profiles"
    __table_args__ = (
        UniqueConstraint("dataset_version_id", "kind", "target_column", "analyzer_version",
                         name="uq_dataset_profiles_version_kind_target_analyzer"),
        CheckConstraint(f"kind IN {PROFILE_KINDS}", name="kind_valid"),
        CheckConstraint(f"status IN {PROFILE_STATUSES}", name="status_valid"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("dataset_versions.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(20))
    target_column: Mapped[str] = mapped_column(String(255), default="", server_default="")
    analyzer_version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))
    result: Mapped[dict | None] = mapped_column(JSONB)
    artifact_key: Mapped[str | None] = mapped_column(String(500))  # e.g. the HTML report
    error: Mapped[str | None] = mapped_column(Text)
    computed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
