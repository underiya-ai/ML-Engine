"""
Phase 9 accounts: sign-up approval, password reset and organization invites by email,
and the platform admin's list of accounts.

Email tokens are random, stored as SHA-256 only, expire, and work once. Answers never tell
whether an email has an account (forgot-password always says "sent").
"""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import BadRequest, Conflict, Forbidden, NotFound
from app.core.security import hash_password, verify_password
from app.models import AccountToken, Organization, OrganizationMember, RefreshToken, User
from app.services import audit


INVITE_ROLES = ("admin", "member", "viewer")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_token(db: Session, purpose: str, email: str, expires: timedelta, **fields) -> str:
    token = secrets.token_urlsafe(32)
    db.add(AccountToken(purpose=purpose, token_hash=_hash(token), email=email, expires_at=_now() + expires, **fields))
    return token


def _valid_token(db: Session, token: str, purpose: str, lock: bool = False) -> AccountToken:
    stmt = select(AccountToken).where(AccountToken.token_hash == _hash(token or ""), AccountToken.purpose == purpose)
    if lock:
        stmt = stmt.with_for_update()
    row = db.scalar(stmt)
    if row is None or row.used_at is not None or row.expires_at <= _now():
        raise BadRequest("This link is invalid or has expired; ask for a new one", code="invalid_token")
    return row


# ---- sign-up -------------------------------------------------------------------------------------

def signup_status(db: Session) -> str:
    """'approved' or 'pending' for a new account; the very first account always runs the platform."""
    mode = get_settings().signup_mode
    if mode == "closed":
        raise Forbidden("Sign-up is closed. Ask an organization admin for an invite.", code="signup_closed")
    return "pending" if mode == "approval" else "approved"


def is_first_account(db: Session) -> bool:
    return not db.scalar(select(func.count()).select_from(User))


def platform_admin_emails(db: Session) -> list[str]:
    return list(db.scalars(select(User.email).where(User.is_platform_admin.is_(True),
                                                    User.approval_status == "approved")))


# ---- password reset ------------------------------------------------------------------------------

def forgot_password(db: Session, email: str, ip: str | None) -> str | None:
    """A reset token for an approved account, or None (the caller answers the same either way)."""
    email = email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    audit.record(db, "auth.password_reset_requested", user_id=user.id if user else None,
                 details=None if user else {"email": email}, ip=ip)
    if user is None or not user.is_active or user.approval_status != "approved":
        return None
    # An older unused link stops working when a new one is sent
    db.execute(update(AccountToken).where(AccountToken.user_id == user.id, AccountToken.purpose == "password_reset",
                                          AccountToken.used_at.is_(None)).values(used_at=_now()))
    return _new_token(db, "password_reset", email, timedelta(minutes=get_settings().password_reset_minutes),
                      user_id=user.id)


def reset_password(db: Session, token: str, password: str, ip: str | None) -> User:
    row = _valid_token(db, token, "password_reset", lock=True)
    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        raise BadRequest("This link is invalid or has expired; ask for a new one", code="invalid_token")
    row.used_at = _now()
    user.password_hash = hash_password(password)
    # Every session on every device has to log in again with the new password
    db.execute(update(RefreshToken).where(RefreshToken.user_id == user.id, RefreshToken.revoked_at.is_(None))
               .values(revoked_at=_now()))
    audit.record(db, "auth.password_reset", user_id=user.id, ip=ip)
    return user


# ---- invites -------------------------------------------------------------------------------------

def create_invite(db: Session, org_id: uuid.UUID, inviter: User, email: str, role: str, ip: str | None) -> str:
    if role not in INVITE_ROLES:
        raise BadRequest(f"Role must be one of {', '.join(INVITE_ROLES)}")
    email = email.strip().lower()
    member = db.scalar(select(OrganizationMember.id).join(User, User.id == OrganizationMember.user_id)
                       .where(OrganizationMember.organization_id == org_id, User.email == email))
    if member:
        raise Conflict("This person is already a member")
    # A new invite to the same email replaces the old one
    db.execute(update(AccountToken).where(AccountToken.organization_id == org_id, AccountToken.email == email,
                                          AccountToken.purpose == "invite", AccountToken.used_at.is_(None))
               .values(used_at=_now()))
    token = _new_token(db, "invite", email, timedelta(days=get_settings().invite_days),
                       organization_id=org_id, role=role, created_by=inviter.id)
    audit.record(db, "member.invite", user_id=inviter.id, organization_id=org_id, details={"email": email, "role": role},
                 ip=ip)
    return token


def pending_invites(db: Session, org_id: uuid.UUID) -> list[dict]:
    rows = db.scalars(select(AccountToken).where(
        AccountToken.organization_id == org_id, AccountToken.purpose == "invite",
        AccountToken.used_at.is_(None), AccountToken.expires_at > _now()).order_by(AccountToken.created_at.desc()))
    return [{"id": r.id, "email": r.email, "role": r.role, "expires_at": r.expires_at, "created_at": r.created_at}
            for r in rows]


def cancel_invite(db: Session, org_id: uuid.UUID, invite_id: uuid.UUID) -> None:
    row = db.scalar(select(AccountToken).where(AccountToken.id == invite_id, AccountToken.organization_id == org_id,
                                               AccountToken.purpose == "invite", AccountToken.used_at.is_(None)))
    if row is None:
        raise NotFound("Invite")
    row.used_at = _now()


def invite_info(db: Session, token: str) -> dict:
    row = _valid_token(db, token, "invite")
    org = db.get(Organization, row.organization_id)
    has_account = bool(db.scalar(select(User.id).where(User.email == row.email)))
    return {"email": row.email, "organization_name": org.name, "role": row.role, "has_account": has_account}


def accept_invite(db: Session, token: str, password: str, full_name: str | None, ip: str | None) -> User:
    """
    New email: creates an approved account (an admin invited them). Existing account: the
    password must be that account's password. Then joins the organization with the invited role.
    """
    row = _valid_token(db, token, "invite", lock=True)
    user = db.scalar(select(User).where(User.email == row.email))
    if user is None:
        if not (full_name or "").strip():
            raise BadRequest("Your name is required")
        if len(password) < 10 or password.isdigit() or password.isalpha():
            raise BadRequest("Password needs at least 10 characters, mixing letters with numbers or symbols",
                             code="weak_password")
        user = User(email=row.email, password_hash=hash_password(password), full_name=full_name.strip(),
                    approval_status="approved", is_platform_admin=False)
        db.add(user)
        db.flush()
        audit.record(db, "auth.register", user_id=user.id, organization_id=row.organization_id,
                     resource_type="user", resource_id=user.id, details={"via": "invite"}, ip=ip)
    else:
        if not verify_password(password, user.password_hash) or not user.is_active:
            raise BadRequest("Incorrect password for this account", code="wrong_password")
        if user.approval_status != "approved":  # an admin's invite is an approval
            user.approval_status = "approved"
    exists = db.scalar(select(OrganizationMember.id).where(OrganizationMember.organization_id == row.organization_id,
                                                           OrganizationMember.user_id == user.id))
    if not exists:
        db.add(OrganizationMember(organization_id=row.organization_id, user_id=user.id, role=row.role))
    row.used_at = _now()
    row.user_id = user.id
    audit.record(db, "member.invite_accepted", user_id=user.id, organization_id=row.organization_id,
                 details={"role": row.role}, ip=ip)
    return user


# ---- platform admin ------------------------------------------------------------------------------

def list_accounts(db: Session, status: str | None = None) -> list[dict]:
    stmt = select(User).order_by(User.created_at.desc()).limit(500)
    if status:
        stmt = stmt.where(User.approval_status == status)
    return [{"id": u.id, "email": u.email, "full_name": u.full_name, "approval_status": u.approval_status,
             "is_platform_admin": u.is_platform_admin, "is_active": u.is_active, "created_at": u.created_at,
             "last_login_at": u.last_login_at} for u in db.scalars(stmt)]


def decide(db: Session, admin: User, user_id: uuid.UUID, approve: bool, ip: str | None) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFound("User")
    if user.id == admin.id:
        raise BadRequest("You cannot change your own account here")
    user.approval_status = "approved" if approve else "rejected"
    if not approve:
        db.execute(update(RefreshToken).where(RefreshToken.user_id == user.id, RefreshToken.revoked_at.is_(None))
                   .values(revoked_at=_now()))
    audit.record(db, "platform.account_approved" if approve else "platform.account_rejected",
                 user_id=admin.id, resource_type="user", resource_id=user.id, ip=ip)
    return user


def make_platform_admin(db: Session, email: str) -> User:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None:
        raise NotFound("User")
    user.is_platform_admin = True
    user.approval_status = "approved"
    audit.record(db, "platform.admin_granted", user_id=user.id, resource_type="user", resource_id=user.id)
    return user
