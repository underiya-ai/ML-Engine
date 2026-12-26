import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response, status
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession, Tenant, client_ip, require
from app.core.errors import BadRequest, Conflict, Forbidden, NotFound
from app.models import Organization, OrganizationMember, User
from app.repositories.tenant import TenantContext
from app.schemas.tenancy import AddMemberRequest, MemberOut, OrganizationOut, UpdateMemberRequest
from app.services import accounts, audit, email


router = APIRouter(prefix="/organizations", tags=["Organizations"])


@router.get("", response_model=list[OrganizationOut])
def list_organizations(user: CurrentUser, db: DbSession):
    return db.scalars(
        select(Organization)
        .join(OrganizationMember, OrganizationMember.organization_id == Organization.id)
        .where(OrganizationMember.user_id == user.id)
        .order_by(OrganizationMember.created_at)
    ).all()


def _members_ctx(org_id: uuid.UUID, ctx: TenantContext) -> TenantContext:
    # The organization in the URL must match the active organization from the header
    if org_id != ctx.organization_id:
        raise NotFound("Organization")
    return ctx


@router.get("/{org_id}/members", response_model=list[MemberOut])
def list_members(org_id: uuid.UUID, ctx: Annotated[TenantContext, Depends(require("member:read"))], db: DbSession):
    _members_ctx(org_id, ctx)
    rows = db.execute(
        select(OrganizationMember, User)
        .join(User, User.id == OrganizationMember.user_id)
        .where(OrganizationMember.organization_id == org_id)
        .order_by(OrganizationMember.created_at)
    ).all()
    return [
        MemberOut(user_id=u.id, email=u.email, full_name=u.full_name, role=m.role, joined_at=m.created_at)
        for m, u in rows
    ]


@router.post("/{org_id}/members", response_model=MemberOut, status_code=status.HTTP_201_CREATED)
def add_member(
    org_id: uuid.UUID,
    body: AddMemberRequest,
    request: Request,
    ctx: Annotated[TenantContext, Depends(require("member:manage"))],
    db: DbSession,
):
    """For now only already-registered users can be added (email invites come later)."""
    _members_ctx(org_id, ctx)

    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None:
        raise NotFound("User")

    exists = db.scalar(
        select(OrganizationMember).where(
            OrganizationMember.organization_id == org_id, OrganizationMember.user_id == user.id
        )
    )
    if exists:
        raise Conflict("User is already a member")

    member = OrganizationMember(organization_id=org_id, user_id=user.id, role=body.role)
    db.add(member)
    audit.record(db, "member.add", user_id=ctx.user.id, organization_id=org_id, resource_type="user",
                 resource_id=user.id, details={"role": body.role}, ip=client_ip(request))
    db.commit()
    return MemberOut(user_id=user.id, email=user.email, full_name=user.full_name, role=member.role,
                     joined_at=member.created_at)


def _get_member(db, org_id, user_id) -> OrganizationMember:
    member = db.scalar(
        select(OrganizationMember).where(
            OrganizationMember.organization_id == org_id, OrganizationMember.user_id == user_id
        )
    )
    if member is None:
        raise NotFound("Member")
    return member


def _owner_count(db, org_id) -> int:
    return db.scalar(
        select(func.count()).where(OrganizationMember.organization_id == org_id, OrganizationMember.role == "owner")
    )


@router.patch("/{org_id}/members/{user_id}", response_model=MemberOut)
def update_member(
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    body: UpdateMemberRequest,
    request: Request,
    ctx: Annotated[TenantContext, Depends(require("member:manage"))],
    db: DbSession,
):
    _members_ctx(org_id, ctx)
    member = _get_member(db, org_id, user_id)

    # Only an owner can grant or remove the owner role
    if "owner" in (body.role, member.role) and ctx.role != "owner":
        raise Forbidden("Only an owner can change owner roles")
    if member.role == "owner" and body.role != "owner" and _owner_count(db, org_id) <= 1:
        raise BadRequest("An organization must keep at least one owner")

    old = member.role
    member.role = body.role
    audit.record(db, "member.role_change", user_id=ctx.user.id, organization_id=org_id, resource_type="user",
                 resource_id=user_id, details={"from": old, "to": body.role}, ip=client_ip(request))
    db.commit()
    user = db.get(User, user_id)
    return MemberOut(user_id=user.id, email=user.email, full_name=user.full_name, role=member.role,
                     joined_at=member.created_at)


@router.delete("/{org_id}/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_member(
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    request: Request,
    ctx: Annotated[TenantContext, Depends(require("member:manage"))],
    db: DbSession,
):
    _members_ctx(org_id, ctx)
    member = _get_member(db, org_id, user_id)

    if member.role == "owner" and ctx.role != "owner":
        raise Forbidden("Only an owner can remove an owner")
    if member.role == "owner" and _owner_count(db, org_id) <= 1:
        raise BadRequest("An organization must keep at least one owner")

    db.delete(member)
    audit.record(db, "member.remove", user_id=ctx.user.id, organization_id=org_id, resource_type="user",
                 resource_id=user_id, ip=client_ip(request))
    db.commit()


@router.get("/{org_id}/invites")
def list_invites(org_id: uuid.UUID, ctx: Annotated[TenantContext, Depends(require("member:manage"))], db: DbSession):
    _members_ctx(org_id, ctx)
    return accounts.pending_invites(db, org_id)


@router.post("/{org_id}/invites", status_code=status.HTTP_201_CREATED)
def invite_member(
    org_id: uuid.UUID,
    body: AddMemberRequest,
    request: Request,
    background: BackgroundTasks,
    ctx: Annotated[TenantContext, Depends(require("member:manage"))],
    db: DbSession,
):
    """Email a one-time link (7 days). New people create their account from it, already approved."""
    _members_ctx(org_id, ctx)
    if not email.configured():
        raise BadRequest("Email is not set up on this server (SMTP_HOST, SMTP_FROM)", code="email_not_configured")
    token = accounts.create_invite(db, org_id, ctx.user, body.email, body.role, client_ip(request))
    org = db.get(Organization, org_id)
    db.commit()
    background.add_task(email.invite, body.email.lower(), token, org.name, ctx.user.full_name, body.role)
    return {"status": "sent", "email": body.email.lower(), "role": body.role}


@router.delete("/{org_id}/invites/{invite_id}", status_code=status.HTTP_204_NO_CONTENT)
def cancel_invite(org_id: uuid.UUID, invite_id: uuid.UUID,
                  ctx: Annotated[TenantContext, Depends(require("member:manage"))], db: DbSession):
    _members_ctx(org_id, ctx)
    accounts.cancel_invite(db, org_id, invite_id)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
