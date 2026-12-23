from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator

from agent.actor_context import ActorContext
from agent.actor_resolution_service import ActorResolutionError
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError
from agent.service_requests import (
    ServiceRequestCreate,
    ServiceRequestRecord,
    ServiceRequestService,
    ServiceRequestStatus,
)
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel

from agent.activity_logs import ActivityActorType
from agent.tenant_membership import TenantMembershipRole


class ServiceRequestActivityItemResponse(BaseModel):
    activity_id: UUID

    action: str
    description: str

    actor_type: ActivityActorType
    tenant_membership_role: Optional[TenantMembershipRole] = None

    changes: Optional[dict[str, dict[str, Any]]] = None
    reason: Optional[str] = None

    occurred_at: datetime


class ServiceRequestActivityHistoryResponse(BaseModel):
    success: bool = True
    activities: list[ServiceRequestActivityItemResponse]

class ServiceRequestRecordResponse(BaseModel):
    success: bool = True
    request: ServiceRequestRecord


class ServiceRequestView(BaseModel):
    """Public list/action representation returned by the domain service."""

    request_id: str
    room: str | None = None
    location: str | None = None
    request: str
    business_id: str
    client_id: str
    quantity: int | None = None
    unit: str | None = None
    display_text: str | None = None
    status: str
    time: str


class ServiceRequestListResponse(BaseModel):
    success: bool = True
    count: int
    requests: list[ServiceRequestView]


class ServiceRequestActionResponse(BaseModel):
    success: bool = True
    request: ServiceRequestView


class ServiceRequestVerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verification_note: str | None = None

    @field_validator("verification_note")
    @classmethod
    def validate_verification_note(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Verification note cannot be empty when provided")
        return value


class ServiceRequestReworkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rework_reason: str

    @field_validator("rework_reason")
    @classmethod
    def validate_rework_reason(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Rework reason is required")
        return value


class ServiceRequestCancellationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cancellation_reason: str

    @field_validator("cancellation_reason")
    @classmethod
    def validate_cancellation_reason(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Cancellation reason is required")
        return value


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

def get_service_request_service(request: Request) -> ServiceRequestService:
    return request.app.state.service_request_service


def get_actor_resolution_service(request: Request):
    return request.app.state.actor_resolution_service


def get_guest_actor(
    business_id: str,
    client_id: str,
    guest_session_token: str | None = Header(
        default=None,
        alias="X-Guest-Session-Token",
    ),
    actor_resolution_service=Depends(get_actor_resolution_service),
) -> ActorContext:
    """Resolve a guest only from a server-validated guest-session token.

    Guest identity is deliberately separate from the authenticated User
    session dependency used by staff and tenant members.
    """
    if not guest_session_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Guest session is required.",
        )

    try:
        actor_context = actor_resolution_service.resolve_guest_actor(
            guest_session_token
        )
    except ActorResolutionError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired guest session.",
        ) from None

    if (
        not isinstance(actor_context, ActorContext)
        or actor_context.actor_type != ActivityActorType.GUEST
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid guest session.",
        )

    # A tenant identifier in the URL selects the requested tenant; it is not
    # proof of guest authority. The resolved session must independently match.
    if (
        actor_context.business_id != business_id
        or actor_context.client_id != client_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Guest session does not belong to this tenant.",
        )

    return actor_context


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_SERVICE_REQUEST_ERROR_STATUS = {
    "Parent service request does not exist for this client": status.HTTP_404_NOT_FOUND,
    "Duplicate request ID": status.HTTP_409_CONFLICT,
    "Request does not exist in repository": status.HTTP_404_NOT_FOUND,
    "Provide exactly one of room_number or location_id": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Verification note cannot be empty when provided": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Rework reason is required": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Cancellation reason is required": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_service_request_value_error(error: ValueError) -> NoReturn:
    message = str(error)
    http_status = _SERVICE_REQUEST_ERROR_STATUS.get(message)

    if http_status is None and message.startswith("Room ") and message.endswith(
        " does not exist for this client"
    ):
        http_status = status.HTTP_404_NOT_FOUND

    if http_status is None and message.startswith("Location ") and message.endswith(
        " does not exist for this client"
    ):
        http_status = status.HTTP_404_NOT_FOUND

    if http_status is None and message.startswith("Location ") and message.endswith(
        " is inactive"
    ):
        http_status = status.HTTP_422_UNPROCESSABLE_CONTENT

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


def _return_service_action_result(result: dict) -> dict:
    """Convert the service's explicit failure results into HTTP errors."""
    if result.get("success") is not False:
        return result

    reason = result.get("reason")
    if reason == "request_not_found":
        http_status = status.HTTP_404_NOT_FOUND
        detail = "Service request does not exist within this tenant."
    elif reason == "invalid_transition":
        http_status = status.HTTP_409_CONFLICT
        detail = "The requested service request transition is not allowed."
    elif reason in {
        "invalid_status",
        "invalid_verification_note",
        "rework_reason_required",
        "invalid_cancellation_reason",
    }:
        http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
        detail = reason.replace("_", " ").capitalize()
    else:
        # Do not turn an unrecognized service failure into a misleading 4xx.
        raise RuntimeError("ServiceRequestService returned an unknown failure result")

    raise HTTPException(status_code=http_status, detail=detail)


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

service_request_router = APIRouter(
    prefix="/{business_id}/{client_id}/service-requests",
    tags=["Service Requests"],
)


@service_request_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=ServiceRequestRecordResponse,
)
def create_service_request(
    business_id: str,
    client_id: str,
    request_data: ServiceRequestCreate,
    actor_context: ActorContext = Depends(get_guest_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    """Create a guest request scoped to the guest session's room/location."""
    try:
        service_request = service_request_service.create_domain_request(
            room_number=request_data.room_number,
            request_type=request_data.request_type,
            business_id=business_id,
            client_id=client_id,
            quantity=request_data.quantity,
            unit=request_data.unit,
            display_text=request_data.display_text,
            category=request_data.category,
            description=request_data.description,
            parent_request_id=request_data.parent_request_id,
            location_id=request_data.location_id,
            location_details=request_data.location_details,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return {"success": True, "request": service_request}


@service_request_router.get(
    "",
    response_model=ServiceRequestListResponse,
)
def list_service_requests(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    """List tenant requests for authorized staff or tenant members."""
    try:
        requests = service_request_service.list_domain_requests(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return {"success": True, "count": len(requests), "requests": requests}


@service_request_router.get(
    "/mine",
    response_model=ServiceRequestListResponse,
)
def list_guest_service_requests(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_guest_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    """List only the requests created under this validated guest session."""
    try:
        requests = service_request_service.list_domain_requests(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return {"success": True, "count": len(requests), "requests": requests}


@service_request_router.post(
    "/{request_id}/start",
    response_model=ServiceRequestActionResponse,
)
def start_service_request(
    business_id: str,
    client_id: str,
    request_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    """Move a pending request to in-progress."""
    try:
        result = service_request_service.update_domain_status(
            request_id=request_id,
            new_status=ServiceRequestStatus.IN_PROGRESS,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return _return_service_action_result(result)


@service_request_router.post(
    "/{request_id}/submit-for-verification",
    response_model=ServiceRequestActionResponse,
)
def submit_service_request_for_verification(
    business_id: str,
    client_id: str,
    request_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    try:
        result = service_request_service.submit_for_verification(
            request_id=request_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return _return_service_action_result(result)


@service_request_router.post(
    "/{request_id}/verify",
    response_model=ServiceRequestActionResponse,
)
def verify_service_request(
    business_id: str,
    client_id: str,
    request_id: UUID,
    request_data: ServiceRequestVerificationRequest | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    try:
        result = service_request_service.verify_request(
            request_id=request_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            verification_note=(
                request_data.verification_note if request_data is not None else None
            ),
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return _return_service_action_result(result)


@service_request_router.post(
    "/{request_id}/reject-verification",
    response_model=ServiceRequestActionResponse,
)
def reject_service_request_verification(
    business_id: str,
    client_id: str,
    request_id: UUID,
    request_data: ServiceRequestReworkRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    try:
        result = service_request_service.reject_verification(
            request_id=request_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            rework_reason=request_data.rework_reason,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return _return_service_action_result(result)


@service_request_router.post(
    "/{request_id}/cancel",
    response_model=ServiceRequestActionResponse,
)
def cancel_service_request(
    business_id: str,
    client_id: str,
    request_id: UUID,
    request_data: ServiceRequestCancellationRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    try:
        result = service_request_service.cancel_domain_request(
            request_id=request_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            cancellation_reason=request_data.cancellation_reason,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_service_request_value_error(exc)

    return _return_service_action_result(result)








@service_request_router.get(
    "/{request_id}/activity",
    response_model=ServiceRequestActivityHistoryResponse,
)
def list_service_request_activity(
    business_id: str,
    client_id: str,
    request_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    service_request_service: ServiceRequestService = Depends(
        get_service_request_service
    ),
):
    """Retrieve authorized activity history for one service request."""

    try:
        activities = (
            service_request_service.list_domain_request_activities(
                request_id=request_id,
                business_id=business_id,
                client_id=client_id,
                actor_context=actor_context,
            )
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Service request not found.",
        ) from None

    return {
        "success": True,
        "activities": [
            activity.model_dump(
                mode="json",
                include={
                    "activity_id",
                    "action",
                    "description",
                    "actor_type",
                    "tenant_membership_role",
                    "changes",
                    "reason",
                    "occurred_at",
                },
            )
            for activity in activities
        ],
    }