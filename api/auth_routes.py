
import os
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from agent.security.authentication_service import (
    AuthenticationService,
    AuthenticationError,
)
from agent.session_service import (
    SessionService,
    SessionError,
)
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.role_permissions import get_permissions_for_role


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


# --------------------------------------------------
# COOKIE CONFIGURATION
# --------------------------------------------------

SESSION_COOKIE_NAME = os.getenv(
    "SESSION_COOKIE_NAME",
    "session_token",
)


def get_cookie_options() -> dict:
    """
    Return the security attributes used when setting
    and clearing the session cookie.
    """

    secure = (
        os.getenv("SESSION_COOKIE_SECURE", "false")
        .strip()
        .lower()
        in {"true", "1", "yes"}
    )

    samesite = os.getenv(
        "SESSION_COOKIE_SAMESITE",
        "lax",
    ).strip().lower()

    if samesite not in {"lax", "strict", "none"}:
        raise RuntimeError("Invalid session cookie SameSite setting.")

    if samesite == "none" and not secure:
        raise RuntimeError(
            "SameSite=None requires Secure cookies."
        )

    return {
        "key": SESSION_COOKIE_NAME,
        "httponly": True,
        "secure": secure,
        "samesite": samesite,
        "path": "/",
    }


def set_session_cookie(
    response: Response,
    token: str,
    expires_at: datetime,
) -> None:
    """
    Store the raw session token in an HttpOnly cookie.

    The raw token is never returned in the JSON response.
    """

    now = datetime.now(timezone.utc)

    max_age = max(
        0,
        int((expires_at - now).total_seconds()),
    )

    response.set_cookie(
        value=token,
        max_age=max_age,
        expires=expires_at,
        **get_cookie_options(),
    )


def clear_session_cookie(response: Response) -> None:
    """Remove the session cookie from the client."""

    response.delete_cookie(**get_cookie_options())


# --------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# --------------------------------------------------

class LoginRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    email: StrictStr = Field(
        min_length=1,
        max_length=254,
    )

    password: StrictStr = Field(
        min_length=1,
        max_length=1024,
    )


class LoginResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    user_id: str
    email: str
    expires_at: datetime





class StaffAssociationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_type: Literal["staff"]
    actor_id: StrictStr
    business_id: StrictStr
    client_id: StrictStr
    role: StaffRole
    permissions: list[StrictStr]


class TenantMembershipAssociationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_type: Literal["tenant_member"]
    actor_id: StrictStr
    business_id: StrictStr
    client_id: StrictStr
    role: TenantMembershipRole
    permissions: list[StrictStr]


AssociationResponse = Annotated[
    StaffAssociationResponse | TenantMembershipAssociationResponse,
    Field(discriminator="actor_type"),
]


class CurrentUserAssociationsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: StrictStr
    associations: list[AssociationResponse]







# --------------------------------------------------
# SERVICE ACCESS
# --------------------------------------------------

def get_authentication_service(
    request: Request,
) -> AuthenticationService:

    return request.app.state.authentication_service


def get_session_service(
    request: Request,
) -> SessionService:

    return request.app.state.session_service


def get_staff_service(request: Request):
    return request.app.state.staff_service


def get_tenant_membership_service(request: Request):
    return request.app.state.tenant_membership_service

# --------------------------------------------------
# 1. LOGIN
# --------------------------------------------------

@router.post(
    "/login",
    response_model=LoginResponse,
    status_code=status.HTTP_200_OK,
)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
):

    authentication_service = get_authentication_service(
        request
    )

    try:
        result = authentication_service.authenticate(
            email=payload.email,
            password=payload.password,
        )

    
    except (AuthenticationError, ValueError):
        from fastapi import HTTPException

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=AuthenticationService.GENERIC_ERROR_MESSAGE,
        )


    # Store the session token in an HttpOnly cookie.
    set_session_cookie(
        response=response,
        token=result.session_token,
        expires_at=result.expires_at,
    )

    # Only safe identity information is returned.
    return LoginResponse(
        user_id=result.user_id,
        email=result.email,
        expires_at=result.expires_at,
    )



@router.get(
    "/me/associations",
    response_model=CurrentUserAssociationsResponse,
    status_code=status.HTTP_200_OK,
)
def get_current_user_associations(request: Request):

    # --------------------------------------------------
    # 1. Retrieve the session token from the HTTPOnly cookie
    # --------------------------------------------------

    token = request.cookies.get(SESSION_COOKIE_NAME)

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=SessionError.PUBLIC_MESSAGE,
        )

    # --------------------------------------------------
    # 2. Validate the session
    # --------------------------------------------------

    session_service = get_session_service(request)

    try:
        authenticated_session = session_service.validate_session(token)

    except SessionError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=SessionError.PUBLIC_MESSAGE,
        ) from None

    # Important:
    # user_id comes from the validated session.
    # We do not accept user_id from the frontend.

    user_id = authenticated_session.user_id

    # --------------------------------------------------
    # 3. Retrieve active Staff associations
    # --------------------------------------------------

    staff_service = get_staff_service(request)

    staff_records = staff_service.list_active_staff_by_user(
        user_id=user_id
    )

    staff_associations = [
        StaffAssociationResponse(
            actor_type="staff",
            actor_id=staff.staff_id,
            business_id=staff.business_id,
            client_id=staff.client_id,
            role=staff.role,
            permissions=sorted(
                permission.value
                for permission in get_permissions_for_role(staff.role)
            ),
        )
        for staff in staff_records
    ]

    # --------------------------------------------------
    # 4. Retrieve active TenantMembership associations
    # --------------------------------------------------

    membership_service = get_tenant_membership_service(request)

    memberships = membership_service.list_active_user_memberships(
        user_id=user_id
    )

    membership_associations = [
        TenantMembershipAssociationResponse(
            actor_type="tenant_member",
            actor_id=membership.membership_id,
            business_id=membership.business_id,
            client_id=membership.client_id,
            role=membership.role,
            permissions=sorted(
                permission.value
                for permission in get_permissions_for_role(membership.role)
            ),
        )
        for membership in memberships
    ]

    # --------------------------------------------------
    # 5. Combine associations
    # --------------------------------------------------

    associations: list[AssociationResponse] = [
        *staff_associations,
        *membership_associations,
    ]

    # Return associations in a deterministic order.
    associations.sort(
        key=lambda association: (
            association.business_id,
            association.client_id,
            association.actor_type,
            association.actor_id,
        )
    )

    # --------------------------------------------------
    # 6. Return the authenticated user's associations
    # --------------------------------------------------

    return CurrentUserAssociationsResponse(
        user_id=user_id,
        associations=associations,
    )








# --------------------------------------------------
# 2. LOGOUT
# --------------------------------------------------

@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
)
def logout(
    request: Request,
    response: Response,
):

    session_service = get_session_service(request)

    token = request.cookies.get(
        SESSION_COOKIE_NAME
    )

    # revoke_session is intentionally idempotent.
    # Missing and unknown tokens are harmless.
    if token:
        session_service.revoke_session(token)

    clear_session_cookie(response)

    return None


# --------------------------------------------------
# 3. LOGOUT ALL SESSIONS
# --------------------------------------------------

@router.post(
    "/logout-all",
    status_code=status.HTTP_204_NO_CONTENT,
)
def logout_all(
    request: Request,
    response: Response,
):

    session_service = get_session_service(request)

    token = request.cookies.get(
        SESSION_COOKIE_NAME
    )

    # A valid current session is required to identify
    # which User's sessions must be revoked.
    if not token:
        error_response = JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "detail": SessionError.PUBLIC_MESSAGE
            },
        )
        clear_session_cookie(error_response)
        return error_response

    try:
        authenticated_session = session_service.validate_session(
            token
        )

    except SessionError:
        error_response = JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "detail": SessionError.PUBLIC_MESSAGE
            },
        )
        clear_session_cookie(error_response)
        return error_response

    # Revoke every session belonging to this User,
    # including the current session.
    session_service.revoke_all_for_user(
        authenticated_session.user_id
    )

    clear_session_cookie(response)

    return None
