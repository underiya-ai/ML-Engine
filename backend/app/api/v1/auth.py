from fastapi import APIRouter, BackgroundTasks, Cookie, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession, client_ip
from app.core.config import get_settings
from app.core.errors import Unauthorized
from app.core.permissions import permissions_for
from app.core.rate_limit import limiter
from app.models import Organization, OrganizationMember
from app.schemas.auth import (AcceptInviteRequest, AuthConfig, ForgotPasswordRequest, LoginRequest, MembershipOut,
                              MeResponse, PendingSignup, RegisterRequest, ResetPasswordRequest, TokenResponse, UserOut)
from app.services import accounts, email
from app.services import auth as auth_service


router = APIRouter(prefix="/auth", tags=["Auth"])

REFRESH_COOKIE = "aml_refresh"
COOKIE_PATH = "/api/v1/auth"


def _set_refresh_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        REFRESH_COOKIE,
        token,
        max_age=settings.refresh_token_days * 24 * 3600,
        httponly=True,              # not readable from JavaScript
        secure=settings.cookie_secure,
        samesite="strict",
        path=COOKIE_PATH,           # only sent to the auth endpoints
    )


def _token_response(response: Response, user, tokens: dict) -> TokenResponse:
    _set_refresh_cookie(response, tokens["refresh_token"])
    return TokenResponse(
        access_token=tokens["access_token"], expires_in=tokens["expires_in"], user=UserOut.model_validate(user)
    )


@router.get("/config", response_model=AuthConfig)
def auth_config():
    """What the login page may offer: sign-up (open / approval / closed) and email links."""
    return AuthConfig(signup_mode=get_settings().signup_mode, email_enabled=email.configured())


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED,
             responses={202: {"model": PendingSignup}})
@limiter.limit("10/hour")
def register(request: Request, response: Response, body: RegisterRequest, db: DbSession,
             background: BackgroundTasks):
    ip = client_ip(request)
    first = accounts.is_first_account(db)
    approval = "approved" if first else accounts.signup_status(db)
    user = auth_service.register(db, email=body.email, password=body.password, full_name=body.full_name, ip=ip,
                                 approval_status=approval, platform_admin=first)
    if approval == "pending":
        admins = accounts.platform_admin_emails(db)
        db.commit()
        for admin in admins:
            background.add_task(email.new_signup, admin, user.email, user.full_name)
        return JSONResponse(PendingSignup(message=(
            "Thanks! Your account is waiting for approval. You will get an email when it is ready.")).model_dump(),
            status_code=status.HTTP_202_ACCEPTED)
    tokens = auth_service.issue_tokens(db, user, user_agent=request.headers.get("user-agent"), ip=ip)
    db.commit()
    return _token_response(response, user, tokens)


@router.post("/login", response_model=TokenResponse)
@limiter.limit("10/minute")
def login(request: Request, response: Response, body: LoginRequest, db: DbSession):
    ip = client_ip(request)
    user = auth_service.authenticate(db, email=body.email, password=body.password, ip=ip)
    tokens = auth_service.issue_tokens(db, user, user_agent=request.headers.get("user-agent"), ip=ip)
    db.commit()
    return _token_response(response, user, tokens)


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit("60/minute")
def refresh(
    request: Request,
    response: Response,
    db: DbSession,
    aml_refresh: str | None = Cookie(default=None),
):
    if not aml_refresh:
        raise Unauthorized("No refresh token")
    user, tokens = auth_service.rotate_refresh_token(
        db, aml_refresh, user_agent=request.headers.get("user-agent"), ip=client_ip(request)
    )
    db.commit()
    return _token_response(response, user, tokens)


@router.post("/forgot-password", status_code=status.HTTP_202_ACCEPTED)
@limiter.limit("5/hour")
def forgot_password(request: Request, body: ForgotPasswordRequest, db: DbSession, background: BackgroundTasks):
    """Always the same answer, so nobody can find out which emails have an account."""
    token = accounts.forgot_password(db, body.email, client_ip(request))
    db.commit()
    if token:
        background.add_task(email.password_reset, body.email.strip().lower(), token)
    return {"status": "sent", "message": "If this email has an account, a reset link is on its way."}


@router.post("/reset-password", status_code=status.HTTP_204_NO_CONTENT)
@limiter.limit("10/hour")
def reset_password(request: Request, body: ResetPasswordRequest, db: DbSession):
    accounts.reset_password(db, body.token, body.password, client_ip(request))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/invites/{token}")
@limiter.limit("30/hour")
def invite_details(request: Request, token: str, db: DbSession):
    return accounts.invite_info(db, token)


@router.post("/invites/accept", response_model=TokenResponse)
@limiter.limit("10/hour")
def accept_invite(request: Request, response: Response, body: AcceptInviteRequest, db: DbSession):
    ip = client_ip(request)
    user = accounts.accept_invite(db, body.token, body.password, body.full_name, ip)
    tokens = auth_service.issue_tokens(db, user, user_agent=request.headers.get("user-agent"), ip=ip)
    db.commit()
    return _token_response(response, user, tokens)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, db: DbSession, aml_refresh: str | None = Cookie(default=None)):
    if aml_refresh:
        auth_service.revoke_refresh_token(db, aml_refresh, client_ip(request))
        db.commit()
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(REFRESH_COOKIE, path=COOKIE_PATH)
    return response


@router.get("/me", response_model=MeResponse)
def me(user: CurrentUser, db: DbSession):
    rows = db.execute(
        select(OrganizationMember, Organization)
        .join(Organization, Organization.id == OrganizationMember.organization_id)
        .where(OrganizationMember.user_id == user.id)
        .order_by(OrganizationMember.created_at)
    ).all()

    return MeResponse(
        user=UserOut.model_validate(user),
        memberships=[
            MembershipOut(
                organization_id=org.id, organization_name=org.name, role=m.role, permissions=permissions_for(m.role)
            )
            for m, org in rows
        ],
    )
