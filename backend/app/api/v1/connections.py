"""
A user's own remote GPU account (Phase 7R): connect, check, disconnect.

The token is checked against the provider (in an isolated helper process), encrypted with
Windows DPAPI and never returned: responses only say who is connected and how much GPU time is
left. Personal per user and organization; members cannot see or use each other's accounts.
"""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field, SecretStr

from app.api.deps import DbSession, client_ip, require
from app.core.errors import BadRequest, NotFound
from app.core.rate_limit import limiter
from app.models import ComputeConnection
from app.repositories.tenant import TenantContext
from app.services import audit
from app.services.remote_gpu import access
from app.services.remote_gpu.provider import Credentials, RemoteError, get_provider
from app.services.remote_gpu.secrets import SecretError, protect, redact

router = APIRouter(tags=["Connected accounts"])

Member = Annotated[TenantContext, Depends(require("workflow:read"))]
Approver = Annotated[TenantContext, Depends(require("workflow:approve"))]

USERNAME = re.compile(r"^[A-Za-z0-9_-]{2,60}$")
TOKEN = re.compile(r"^[A-Za-z0-9_.-]{20,400}$")


class KaggleIn(BaseModel):
    token: SecretStr | None = Field(None, description="A Kaggle API token (KGAT_...), from kaggle.com > Settings")
    username: str | None = Field(None, description="Only with a legacy key (kaggle.json)")
    key: SecretStr | None = Field(None, description="Legacy API key from kaggle.json")


class ConnectionOut(BaseModel):
    provider: str
    label: str
    connected: bool
    username: str | None = None
    token_kind: str | None = None
    verified_at: str | None = None
    last_error: str | None = None
    gpu_hours_left: float | None = None
    gpu_hours_allowed: float | None = None
    quota_refresh: str | None = None


def _out(found: ComputeConnection | None, account=None) -> ConnectionOut:
    if found is None:
        return ConnectionOut(provider="kaggle", label="Kaggle GPU", connected=False)
    return ConnectionOut(provider="kaggle", label="Kaggle GPU", connected=True, username=found.external_username,
                         token_kind=found.token_kind,
                         verified_at=found.verified_at.isoformat() if found.verified_at else None,
                         last_error=found.last_error,
                         gpu_hours_left=getattr(account, "gpu_hours_left", None),
                         gpu_hours_allowed=getattr(account, "gpu_hours_allowed", None),
                         quota_refresh=getattr(account, "quota_refresh", None))


def _credentials(body: KaggleIn) -> Credentials:
    if body.token is not None:
        token = body.token.get_secret_value().strip()
        if not TOKEN.match(token):
            raise BadRequest("That does not look like a Kaggle API token", code="invalid_token")
        return Credentials(kind="api_token", token=token)
    if body.key is not None and body.username:
        key, username = body.key.get_secret_value().strip(), body.username.strip()
        if not USERNAME.match(username) or not TOKEN.match(key):
            raise BadRequest("Check the Kaggle username and key", code="invalid_token")
        return Credentials(kind="legacy_key", token=key, username=username)
    raise BadRequest("Send a Kaggle API token, or a username and legacy key", code="invalid_token")


@router.get("/me/connections", response_model=list[ConnectionOut])
def list_connections(ctx: Member, db: DbSession):
    return [_out(access.connection(db, ctx.organization_id, ctx.user.id))]


@router.put("/me/connections/kaggle", response_model=ConnectionOut)
@limiter.limit("10/hour")
def connect_kaggle(request: Request, body: KaggleIn, ctx: Approver, db: DbSession):
    """Check the token with Kaggle, then store it encrypted. The token is never sent back."""
    creds = _credentials(body)
    try:
        account = get_provider().verify(creds)
    except RemoteError as exc:
        advice = f" {exc.advice}" if exc.advice else ""
        raise BadRequest(f"Kaggle did not accept this account: {redact(exc.message, creds.token)}.{advice}",
                         code=f"kaggle_{exc.kind}") from None
    try:
        sealed = protect(creds.token)
    except SecretError as exc:
        raise BadRequest(f"The token cannot be stored securely on this server: {exc}", code="secret_store") from None
    found = access.connection(db, ctx.organization_id, ctx.user.id)
    if found is None:
        found = ComputeConnection(organization_id=ctx.organization_id, user_id=ctx.user.id, provider="kaggle",
                                  external_username=account.username, token_kind=creds.kind, token_encrypted=sealed)
        db.add(found)
    found.external_username, found.token_kind, found.token_encrypted = account.username, creds.kind, sealed
    access.mark(db, found, None)
    audit.record(db, "connection.kaggle.connect", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="compute_connection", ip=client_ip(request),
                 details={"username": account.username, "token_kind": creds.kind})
    db.commit()
    db.refresh(found)
    return _out(found, account)


@router.post("/me/connections/kaggle/check", response_model=ConnectionOut)
@limiter.limit("30/hour")
def check_kaggle(request: Request, ctx: Approver, db: DbSession):
    """Check the saved account again (and read the GPU time left)."""
    found = access.connection(db, ctx.organization_id, ctx.user.id)
    if found is None:
        raise NotFound("Kaggle connection")
    account = None
    try:
        account = get_provider().verify(access.credentials(found))
        access.mark(db, found, None)
    except SecretError as exc:
        access.mark(db, found, f"The saved token cannot be read on this server ({exc}); connect again")
    except RemoteError as exc:
        access.mark(db, found, f"{exc.message} {exc.advice or ''}".strip())
    db.commit()
    db.refresh(found)
    return _out(found, account)


@router.delete("/me/connections/kaggle", status_code=status.HTTP_204_NO_CONTENT)
def disconnect_kaggle(request: Request, ctx: Member, db: DbSession):
    found = access.connection(db, ctx.organization_id, ctx.user.id)
    if found is None:
        raise NotFound("Kaggle connection")
    db.delete(found)
    audit.record(db, "connection.kaggle.disconnect", user_id=ctx.user.id, organization_id=ctx.organization_id,
                 resource_type="compute_connection", ip=client_ip(request))
    db.commit()
