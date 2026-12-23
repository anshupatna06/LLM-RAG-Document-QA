
from typing import Annotated

from fastapi import (
    Cookie,
    Depends,
    Header,
    HTTPException,
    Request,
    status,
)

from agent.actor_context import ActorContext
from agent.session_service import SessionError
from agent.actor_resolution_service import ActorResolutionError


SESSION_COOKIE_NAME = "session_token"


def get_session_service(request: Request):
    return request.app.state.session_service


def get_actor_resolution_service(request: Request):
    return request.app.state.actor_resolution_service


def get_authenticated_actor(
    request:Request,
    business_id: str,
    client_id: str,
    session_token: Annotated[
        str | None,
        Cookie(alias=SESSION_COOKIE_NAME)
    ] = None,
    actor_type: Annotated[
        str | None,
        Header(alias="X-Actor-Type")
    ] = None,

    selected_staff_id: Annotated[
        str | None,
        Header(alias="X-Staff-ID"),
    ] = None,
    session_service=Depends(get_session_service),
    actor_resolution_service=Depends(get_actor_resolution_service),
) -> ActorContext:

    print(
        "AUTHENTICATED ACTOR DEPENDENCY:",
            request.method,
            request.url.path,
            "actor_type:",
            actor_type,
        )

    # 1. Require a session cookie.
    if not session_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required."
        )

    # 2. Validate the session.
    try:
        authenticated_session = session_service.validate_session(
            session_token
        )

    except SessionError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session."
        )

    # 3. Resolve the requested actor type.
    if actor_type == "staff":

        if not selected_staff_id or not selected_staff_id.strip():
            raise HTTPException(
                status_code=400,
                detail="X-Staff-ID header is required for staff actors.",
            )

        try:
            return actor_resolution_service.resolve_staff_actor(
                authenticated_session=authenticated_session,
                business_id=business_id,
                client_id=client_id,
                staff_id=selected_staff_id.strip(),
            )

        except ActorResolutionError:
            raise HTTPException(
                status_code=403,
                detail="You are not authorized to access this Staff association.",
            )

    elif actor_type == "tenant_member":
        try:
            return actor_resolution_service.resolve_tenant_member_actor(
                authenticated_session=authenticated_session,
                business_id=business_id,
                client_id=client_id
            )

        except ActorResolutionError:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No active tenant membership exists for this tenant."
            )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported X-Actor-Type."
    )
