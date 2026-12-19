"""Workspace API keys for inference. The raw key is shown once; only its SHA-256 is stored."""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFound
from app.models import ApiKey
from app.repositories.tenant import TenantContext
from app.services import audit


PREFIX = "aml_"
SCOPES = ("predict",)
TOUCH_EVERY = timedelta(minutes=1)  # last_used_at is not rewritten on every call


def _hash(raw: str) -> str:
    # High-entropy random keys: a fast hash is enough (unlike passwords) and keeps lookups indexable
    return hashlib.sha256(raw.encode()).hexdigest()


def _dict(key: ApiKey) -> dict:
    return {"id": str(key.id), "name": key.name, "prefix": key.prefix, "scopes": key.scopes,
            "created_at": key.created_at, "last_used_at": key.last_used_at, "expires_at": key.expires_at,
            "revoked_at": key.revoked_at, "active": key.revoked_at is None and not _expired(key)}


def _expired(key: ApiKey) -> bool:
    return key.expires_at is not None and key.expires_at <= datetime.now(timezone.utc)


def create(db: Session, ctx: TenantContext, name: str, expires_days: int | None, ip: str | None) -> dict:
    raw = PREFIX + secrets.token_urlsafe(32)
    key = ApiKey(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, name=name.strip(),
                 prefix=raw[:12], key_hash=_hash(raw), scopes=list(SCOPES), created_by=ctx.user.id,
                 expires_at=datetime.now(timezone.utc) + timedelta(days=expires_days) if expires_days else None)
    db.add(key)
    db.flush()
    audit.record(db, "api_key.created", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="api_key", resource_id=key.id, details={"name": key.name}, ip=ip)
    db.commit()
    return {**_dict(key), "key": raw, "note": "Copy this key now: it is not shown again."}


def list_keys(db: Session, ctx: TenantContext) -> list[dict]:
    rows = db.scalars(select(ApiKey).where(ApiKey.organization_id == ctx.organization_id,
                                           ApiKey.workspace_id == ctx.workspace_id)
                      .order_by(ApiKey.created_at.desc())).all()
    return [_dict(k) for k in rows]


def revoke(db: Session, ctx: TenantContext, key_id: uuid.UUID, ip: str | None) -> dict:
    key = db.scalar(select(ApiKey).where(ApiKey.id == key_id, ApiKey.organization_id == ctx.organization_id,
                                         ApiKey.workspace_id == ctx.workspace_id))
    if key is None:
        raise NotFound("API key")
    if key.revoked_at is None:
        key.revoked_at = datetime.now(timezone.utc)
        audit.record(db, "api_key.revoked", user_id=ctx.user.id, organization_id=ctx.organization_id,
                     resource_type="api_key", resource_id=key.id, ip=ip)
        db.commit()
    return _dict(key)


def authenticate(db: Session, raw: str, scope: str) -> ApiKey | None:
    if not raw or not raw.startswith(PREFIX):
        return None
    key = db.scalar(select(ApiKey).where(ApiKey.key_hash == _hash(raw)))
    if key is None or key.revoked_at is not None or _expired(key) or scope not in (key.scopes or []):
        return None
    now = datetime.now(timezone.utc)
    if key.last_used_at is None or now - key.last_used_at > TOUCH_EVERY:
        key.last_used_at = now
        db.commit()
    return key
