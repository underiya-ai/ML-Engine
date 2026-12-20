import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, LargeBinary, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IdMixin, TimestampMixin

COMPUTE_PROVIDERS = ("kaggle",)
TOKEN_KINDS = ("api_token", "legacy_key")


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" for v in values)


class ComputeConnection(IdMixin, TimestampMixin, Base):
    """
    A user's own account on a remote GPU service (Phase 7R). Personal: a run uses the account of
    the user who approved its training, never another member's. The token is DPAPI-encrypted and
    never returned by the API.
    """

    __tablename__ = "compute_connections"
    __table_args__ = (
        UniqueConstraint("organization_id", "user_id", "provider", name="uq_compute_connections_user_provider"),
        CheckConstraint(f"provider IN ({_sql_list(COMPUTE_PROVIDERS)})", name="provider_valid"),
        CheckConstraint(f"token_kind IN ({_sql_list(TOKEN_KINDS)})", name="token_kind_valid"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(20))
    external_username: Mapped[str] = mapped_column(String(120))
    token_kind: Mapped[str] = mapped_column(String(20))
    token_encrypted: Mapped[bytes] = mapped_column(LargeBinary)
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(String(500))
