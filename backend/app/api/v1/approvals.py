import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from app.api.deps import DbSession, client_ip, require
from app.models.approval import APPROVAL_STATUSES
from app.repositories.tenant import TenantContext
from app.services import approvals as approval_service
from app.services import workflows as workflow_service


router = APIRouter(prefix="/approvals", tags=["Approvals"])

Reader = Annotated[TenantContext, Depends(require("workflow:read"))]
Approver = Annotated[TenantContext, Depends(require("workflow:approve"))]


class DecisionRequest(BaseModel):
    action: Literal["approve", "reject"]
    # Plan gates: {"steps": [...]} (cleaning) or {"actions": [...]} (encoding / scaling); omit = as proposed
    plan: dict[str, Any] | None = None
    # Review only
    columns_to_remove: list[str] = Field(default_factory=list, max_length=5000)
    target_column: str | None = Field(default=None, max_length=255)
    comment: str | None = Field(default=None, max_length=2000)


@router.get("")
def list_approvals(
    ctx: Reader, db: DbSession,
    status: Literal[(*APPROVAL_STATUSES, "all")] = "pending",  # type: ignore[valid-type]
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
):
    """Approvals of the current workspace, newest first (default: pending; status=all for every status)."""
    items, total = approval_service.list_approvals(db, ctx, None if status == "all" else status, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{approval_id}")
def get_approval(approval_id: uuid.UUID, ctx: Reader, db: DbSession):
    return approval_service.detail(db, approval_service.get(db, ctx, approval_id))


@router.post("/{approval_id}/decision")
def decide(approval_id: uuid.UUID, body: DecisionRequest, request: Request, ctx: Approver, db: DbSession):
    """
    Approve (optionally with an edited plan) or reject. A rejected approval cancels the
    workflow; earlier stage versions stay. Invalid edits: 400 with per-item reasons.
    """
    approval = approval_service.get(db, ctx, approval_id)
    decision = body.model_dump(exclude={"target_column"})
    if "target_column" in body.model_fields_set:
        decision["target_column"] = body.target_column
    workflow = approval_service.decide(db, ctx, approval, decision, client_ip(request))
    return {"approval": approval_service.detail(db, approval), "workflow": workflow_service.snapshot(db, workflow)}
