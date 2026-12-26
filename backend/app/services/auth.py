"""Register, login, refresh-token rotation, logout."""

import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import Conflict, Forbidden, Unauthorized
from app.core.security import (
    create_access_token,
    hash_password,
    hash_refresh_token,
    needs_rehash,
    new_refresh_token,
    verify_password,
)
from app.models import Organization, OrganizationMember, RefreshToken, User, Workspace
from app.services import audit


# Against timing attacks: verify a hash even when the user does not exist
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _unique_slug(db: Session, name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "org"
    slug = base
    while db.scalar(select(Organization.id).where(Organization.slug == slug)):
        slug = f"{base}-{secrets.token_hex(3)}"
    return slug


def register(db: Session, *, email: str, password: str, full_name: str, ip: str | None,
             approval_status: str = "approved", platform_admin: bool = False) -> User:
    """New user + their personal organization (as owner) + a 'Default' workspace."""

    email = email.strip().lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise Conflict("An account with this email already exists")

    user = User(email=email, password_hash=hash_password(password), full_name=full_name.strip(),
                approval_status=approval_status, is_platform_admin=platform_admin)
    db.add(user)
    db.flush()

    org_name = f"{user.full_name}'s organization"
    organization = Organization(name=org_name, slug=_unique_slug(db, org_name))
    db.add(organization)
    db.flush()

    db.add(OrganizationMember(organization_id=organization.id, user_id=user.id, role="owner"))
    workspace = Workspace(organization_id=organization.id, name="Default")
    db.add(workspace)
    db.flush()

    audit.record(db, "auth.register", user_id=user.id, organization_id=organization.id,
                 resource_type="user", resource_id=user.id, ip=ip,
                 details={"approval_status": approval_status, "platform_admin": platform_admin})
    return user


def authenticate(db: Session, *, email: str, password: str, ip: str | None) -> User:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))

    if user is None:
        verify_password(password, _DUMMY_HASH)
        audit.record(db, "auth.login_failed", details={"email": email.strip().lower()}, ip=ip)
        db.commit()
        raise Unauthorized("Incorrect email or password")

    if not verify_password(password, user.password_hash) or not user.is_active:
        audit.record(db, "auth.login_failed", user_id=user.id, ip=ip)
        db.commit()
        raise Unauthorized("Incorrect email or password")

    # Only after the right password: the answer then tells nothing to someone guessing emails
    if user.approval_status == "pending":
        raise Forbidden("Your account is waiting for approval. You will get an email when it is ready.",
                        code="approval_pending")
    if user.approval_status == "rejected":
        raise Forbidden("Your account request was not approved.", code="approval_rejected")

    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)

    user.last_login_at = _now()
    audit.record(db, "auth.login", user_id=user.id, ip=ip)
    return user


def issue_tokens(
    db: Session, user: User, *, family_id: uuid.UUID | None = None, user_agent: str | None = None, ip: str | None = None
) -> dict:
    access_token, expires_in = create_access_token(user.id)
    raw_refresh, refresh_hash = new_refresh_token()

    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=refresh_hash,
            family_id=family_id or uuid.uuid4(),
            expires_at=_now() + timedelta(days=get_settings().refresh_token_days),
            user_agent=(user_agent or "")[:400] or None,
            ip=ip,
        )
    )

    return {"access_token": access_token, "expires_in": expires_in, "refresh_token": raw_refresh}


def rotate_refresh_token(db: Session, raw_token: str, *, user_agent: str | None, ip: str | None) -> tuple[User, dict]:
    """
    Swap a refresh token for a new one.
    If an already-revoked token shows up again (a sign of theft),
    revoke every token in that family.
    """

    token = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token)))

    if token is None:
        raise Unauthorized("Invalid refresh token")

    if token.revoked_at is not None:
        db.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == token.family_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=_now())
        )
        audit.record(db, "auth.refresh_reuse_detected", user_id=token.user_id, ip=ip,
                     details={"family_id": str(token.family_id)})
        db.commit()
        raise Unauthorized("Refresh token reuse detected; please log in again")

    if token.expires_at <= _now():
        raise Unauthorized("Refresh token expired")

    user = db.get(User, token.user_id)
    if user is None or not user.is_active or user.approval_status != "approved":
        raise Unauthorized("User not found or inactive")

    token.revoked_at = _now()
    tokens = issue_tokens(db, user, family_id=token.family_id, user_agent=user_agent, ip=ip)
    return user, tokens


def revoke_refresh_token(db: Session, raw_token: str, ip: str | None) -> None:
    token = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token)))
    if token and token.revoked_at is None:
        token.revoked_at = _now()
        audit.record(db, "auth.logout", user_id=token.user_id, ip=ip)
