from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.operational_tasks import (
    OperationalTaskRecord,
    OperationalTaskService,
    TaskPriority,
    TaskPrioritySource,
    TaskSourceType,
)
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class OperationalTaskCreateRequest(BaseModel):
    """Fields a client may provide when creating an operational task."""

    model_config = ConfigDict(extra="forbid")

    department_id: UUID
    title: str
    requires_verification: bool
    room_id: UUID | None = None
    location_id: UUID | None = None
    description: str | None = None
    priority: TaskPriority = TaskPriority.NORMAL
    source_service_request_id: UUID | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Title cannot be empty")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Description cannot be empty when provided")
        return value

    @model_validator(mode="after")
    def validate_physical_target(self):
        if self.room_id is not None and self.location_id is not None:
            raise ValueError("A task cannot target both a room and a location")
        return self


class OperationalTaskNoteRequest(BaseModel):
    """Optional note used when completing or submitting a task for verification."""

    model_config = ConfigDict(extra="forbid")

    completion_note: str | None = None

    @field_validator("completion_note")
    @classmethod
    def validate_completion_note(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Completion note cannot be empty when provided")
        return value


class OperationalTaskVerificationRequest(BaseModel):
    """Optional note supplied by the supervisor when verifying a task."""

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


class OperationalTaskRejectionRequest(BaseModel):
    """A reason is required when a supervisor rejects task verification."""

    model_config = ConfigDict(extra="forbid")

    reason: str

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Rejection reason is required")
        return value


class OperationalTaskResponse(BaseModel):
    success: bool = True
    task: OperationalTaskRecord



class OperationalTaskListResponse(BaseModel):
    success: bool = True
    count: int
    tasks: list[OperationalTaskRecord]
# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

def get_operational_task_service(request: Request) -> OperationalTaskService:
    return request.app.state.operational_task_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_OPERATIONAL_TASK_ERROR_STATUS = {
    "Operational task does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Source service request does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Room does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Location does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Department not found": status.HTTP_404_NOT_FOUND,
    "Department does not exist in repository": status.HTTP_404_NOT_FOUND,
    "Only open tasks can be started": status.HTTP_409_CONFLICT,
    "Only in-progress tasks can be completed": status.HTTP_409_CONFLICT,
    "This task requires verification. Submit it for verification instead.": status.HTTP_409_CONFLICT,
    "Only in-progress tasks can be submitted for verification": status.HTTP_409_CONFLICT,
    "This task does not require verification": status.HTTP_409_CONFLICT,
    "Only tasks awaiting verification can be verified": status.HTTP_409_CONFLICT,
    "Only tasks awaiting verification can be rejected": status.HTTP_409_CONFLICT,
    "A task already exists for this schedule occurrence": status.HTTP_409_CONFLICT,
    "A task cannot target both a room and a location": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Service request ID is required for this task source": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Service request ID is only allowed for SERVICE_REQUEST tasks": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Inactive departments cannot receive new tasks": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Inactive locations cannot receive new tasks": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Rejection reason is required": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_operational_task_value_error(error: ValueError) -> NoReturn:
    """Translate known domain errors without masking unexpected ValueErrors."""

    message = str(error)
    http_status = _OPERATIONAL_TASK_ERROR_STATUS.get(message)

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Operational task routes
# -----------------------------------------------------------------------------

operational_task_router = APIRouter(
    prefix="/{business_id}/{client_id}/operational-tasks",
    tags=["Operational Tasks"],
)


@operational_task_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=OperationalTaskResponse,
)
def create_operational_task(
    business_id: str,
    client_id: str,
    request_data: OperationalTaskCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    # Source type is derived by the server. Clients cannot claim that a task
    # originated from a schedule or system event, which are trusted workflows.
    source_type = (
        TaskSourceType.SERVICE_REQUEST
        if request_data.source_service_request_id is not None
        else TaskSourceType.MANUAL
    )

    try:
        task = operational_task_service.create_task(
            business_id=business_id,
            client_id=client_id,
            department_id=request_data.department_id,
            title=request_data.title,
            actor_context=actor_context,
            requires_verification=request_data.requires_verification,
            room_id=request_data.room_id,
            location_id=request_data.location_id,
            description=request_data.description,
            priority=request_data.priority,
            # Priority provenance is server-controlled; a client must not
            # assert that a manager override occurred.
            priority_source=TaskPrioritySource.SYSTEM,
            source_type=source_type,
            source_service_request_id=request_data.source_service_request_id,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}


@operational_task_router.post(
    "/{task_id}/start",
    response_model=OperationalTaskResponse,
)
def start_operational_task(
    business_id: str,
    client_id: str,
    task_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        task = operational_task_service.start_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}


@operational_task_router.post(
    "/{task_id}/complete",
    response_model=OperationalTaskResponse,
)
def complete_operational_task(
    business_id: str,
    client_id: str,
    task_id: UUID,
    request_data: OperationalTaskNoteRequest | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        task = operational_task_service.complete_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            completion_note=(
                request_data.completion_note if request_data is not None else None
            ),
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}


@operational_task_router.post(
    "/{task_id}/submit-for-verification",
    response_model=OperationalTaskResponse,
)
def submit_operational_task_for_verification(
    business_id: str,
    client_id: str,
    task_id: UUID,
    request_data: OperationalTaskNoteRequest | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        task = operational_task_service.submit_for_verification(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            completion_note=(
                request_data.completion_note if request_data is not None else None
            ),
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}


@operational_task_router.post(
    "/{task_id}/verify",
    response_model=OperationalTaskResponse,
)
def verify_operational_task(
    business_id: str,
    client_id: str,
    task_id: UUID,
    request_data: OperationalTaskVerificationRequest | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        task = operational_task_service.verify_task(
            task_id=task_id,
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
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}


@operational_task_router.post(
    "/{task_id}/reject-verification",
    response_model=OperationalTaskResponse,
)
def reject_operational_task_verification(
    business_id: str,
    client_id: str,
    task_id: UUID,
    request_data: OperationalTaskRejectionRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        task = operational_task_service.reject_verification(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            reason=request_data.reason,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {"success": True, "task": task}




@operational_task_router.get(
    "",
    response_model=OperationalTaskListResponse,
)
def list_operational_tasks(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    operational_task_service: OperationalTaskService = Depends(
        get_operational_task_service
    ),
):
    try:
        tasks = operational_task_service.list_tasks(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_operational_task_value_error(exc)

    return {
        "success": True,
        "count": len(tasks),
        "tasks": tasks,
    }