"""Auth and tenant dependencies. Every protected route goes through these."""

import uuid
from typing import Annotated

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import Forbidden, NotFound, Unauthorized
from app.core.logging import org_id_var, user_id_var
from app.core.permissions import has_permission
from app.db.session import get_db
from app.models import Organization, OrganizationMember, User, Workspace
from app.repositories.tenant import TenantContext


DbSession = Annotated[Session, Depends(get_db)]
_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    db: DbSession,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    from app.core.security import decode_access_token

    if credentials is None:
        raise Unauthorized()

    user_id = decode_access_token(credentials.credentials)
    if user_id is None:
        raise Unauthorized("Invalid or expired token")

    user = db.get(User, user_id)
    if user is None or not user.is_active or user.approval_status != "approved":
        raise Unauthorized("User not found or inactive")

    user_id_var.set(str(user.id))
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def _parse_uuid(value: str | None, what: str) -> uuid.UUID | None:
    if not value:
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        raise NotFound(what)


def get_tenant_context(
    db: DbSession,
    user: CurrentUser,
    x_organization_id: Annotated[str | None, Header()] = None,
    x_workspace_id: Annotated[str | None, Header()] = None,
) -> TenantContext:
    """
    Active organization and workspace come from the request headers.
    Without headers, the user's first organization / first workspace is used.
    If the user is not a member of that organization, respond with 404.
    """

    org_id = _parse_uuid(x_organization_id, "Organization")

    stmt = (
        select(OrganizationMember, Organization)
        .join(Organization, Organization.id == OrganizationMember.organization_id)
        .where(OrganizationMember.user_id == user.id)
        .order_by(OrganizationMember.created_at)
    )
    if org_id:
        stmt = stmt.where(OrganizationMember.organization_id == org_id)

    row = db.execute(stmt.limit(1)).first()
    if row is None:
        raise NotFound("Organization")

    membership, organization = row

    ws_id = _parse_uuid(x_workspace_id, "Workspace")
    ws_stmt = select(Workspace).where(Workspace.organization_id == organization.id)
    ws_stmt = ws_stmt.where(Workspace.id == ws_id) if ws_id else ws_stmt.order_by(Workspace.created_at)
    workspace = db.scalar(ws_stmt.limit(1))
    if workspace is None:
        raise NotFound("Workspace")

    org_id_var.set(str(organization.id))
    return TenantContext(user=user, organization=organization, role=membership.role, workspace=workspace)


Tenant = Annotated[TenantContext, Depends(get_tenant_context)]


def require(permission: str):
    """Route dependency: the caller's role must include this permission."""

    def checker(ctx: Tenant) -> TenantContext:
        if not has_permission(ctx.role, permission):
            raise Forbidden(f"Your role '{ctx.role}' cannot perform '{permission}'")
        return ctx

    return checker


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None
