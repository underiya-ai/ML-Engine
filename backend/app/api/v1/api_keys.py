import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field

from app.api.deps import DbSession, client_ip, require
from app.repositories.tenant import TenantContext
from app.services import api_keys


router = APIRouter(prefix="/api-keys", tags=["API keys"])

Manager = Annotated[TenantContext, Depends(require("apikey:manage"))]


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    expires_days: int | None = Field(default=None, ge=1, le=730)
    model_id: uuid.UUID | None = None   # None: every model of the workspace


@router.get("")
def list_keys(ctx: Manager, db: DbSession):
    return api_keys.list_keys(db, ctx)


@router.post("", status_code=status.HTTP_201_CREATED)
def create_key(body: CreateKeyRequest, request: Request, ctx: Manager, db: DbSession):
    """The key is returned once; only its hash is stored."""
    return api_keys.create(db, ctx, body.name, body.expires_days, client_ip(request), model_id=body.model_id)


@router.delete("/{key_id}")
def revoke_key(key_id: uuid.UUID, request: Request, ctx: Manager, db: DbSession):
    return api_keys.revoke(db, ctx, key_id, client_ip(request))
