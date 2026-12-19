import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from app.api.deps import DbSession, require
from app.repositories.tenant import TenantContext
from app.services import models as model_service


router = APIRouter(prefix="/notifications", tags=["Notifications"])

Reader = Annotated[TenantContext, Depends(require("workflow:read"))]


class MarkRead(BaseModel):
    ids: list[uuid.UUID] | None = None  # none = all


@router.get("")
def list_notifications(ctx: Reader, db: DbSession, unread_only: bool = False,
                       limit: int = Query(30, ge=1, le=100)):
    """The signed-in user's notifications in this organization, newest first."""
    return model_service.notifications(db, ctx, unread_only, limit)


@router.post("/read")
def mark_read(body: MarkRead, ctx: Reader, db: DbSession):
    return {"marked": model_service.mark_read(db, ctx, body.ids)}
