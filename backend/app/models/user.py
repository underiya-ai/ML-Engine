from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, String, false
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, IdMixin, TimestampMixin


APPROVAL_STATUSES = ("approved", "pending", "rejected")


class User(IdMixin, TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint(f"approval_status IN {APPROVAL_STATUSES}", name="approval_status_valid"),)

    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)  # hamesha lowercase
    password_hash: Mapped[str] = mapped_column(String(255))
    full_name: Mapped[str] = mapped_column(String(200))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # SIGNUP_MODE=approval: a new account waits until a platform admin approves it (Phase 9)
    approval_status: Mapped[str] = mapped_column(String(20), default="approved", server_default="approved")
    # Runs the platform (approves accounts, sees the System page). Not an organization role.
    is_platform_admin: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    memberships: Mapped[list["OrganizationMember"]] = relationship(back_populates="user")  # noqa: F821
