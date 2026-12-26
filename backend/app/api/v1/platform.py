"""Usage of the active organization, and the platform admin's pages (accounts, system status)."""

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request

from app.api.deps import CurrentUser, DbSession, Tenant, client_ip
from app.core.errors import Forbidden
from app.models import User
from app.services import accounts, email, system, usage


router = APIRouter(tags=["Platform"])


def platform_admin(user: CurrentUser) -> User:
    if not user.is_platform_admin:
        raise Forbidden("Only the platform admin can do this")
    return user


PlatformAdmin = Annotated[User, Depends(platform_admin)]


@router.get("/usage")
def organization_usage(ctx: Tenant, db: DbSession):
    """What the active organization uses, next to its limits."""
    return usage.summary(db, ctx.organization_id)


@router.get("/admin/accounts")
def list_accounts(_: PlatformAdmin, db: DbSession,
                  status: Annotated[Literal["pending", "approved", "rejected"] | None, Query()] = None):
    return accounts.list_accounts(db, status)


def _decide(user_id: uuid.UUID, approve: bool, request: Request, background: BackgroundTasks, admin: User, db):
    user = accounts.decide(db, admin, user_id, approve, client_ip(request))
    db.commit()
    background.add_task(email.account_approved if approve else email.account_rejected, user.email)
    return {"id": user.id, "email": user.email, "approval_status": user.approval_status}


@router.post("/admin/accounts/{user_id}/approve")
def approve_account(user_id: uuid.UUID, request: Request, background: BackgroundTasks, admin: PlatformAdmin,
                    db: DbSession):
    return _decide(user_id, True, request, background, admin, db)


@router.post("/admin/accounts/{user_id}/reject")
def reject_account(user_id: uuid.UUID, request: Request, background: BackgroundTasks, admin: PlatformAdmin,
                   db: DbSession):
    return _decide(user_id, False, request, background, admin, db)


@router.get("/admin/system")
def system_status(_: PlatformAdmin, db: DbSession):
    return system.status(db)
