from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, field_validator

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.work_assignments import WorkAssignmentRecord
from agent.work_assignment_service import WorkAssignmentService
from api.dependencies import get_authenticated_actor
from agent.operational_tasks import OperationalTaskRecord

# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class StaffWorkItemResponse(BaseModel):
    assignment: WorkAssignmentRecord
    task: OperationalTaskRecord


class StaffWorkItemsResponse(BaseModel):
    success: bool = True
    work_items: list[StaffWorkItemResponse]


class WorkAssignmentCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completion_note: str | None = None

    @field_validator("completion_note")
    @classmethod
    def validate_completion_note(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError(
                    "Completion note cannot contain only whitespace"
                )
        return value


class WorkAssignmentCreateRequest(BaseModel):
    """Fields a client may provide when assigning a staff member to a task."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID
    staff_id: str

    @field_validator("staff_id")
    @classmethod
    def validate_staff_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("staff_id cannot be empty")
        return value


class WorkAssignmentLeadRequest(BaseModel):
    """The currently assigned staff member who should become task lead."""

    model_config = ConfigDict(extra="forbid")

    staff_id: str

    @field_validator("staff_id")
    @classmethod
    def validate_staff_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("staff_id cannot be empty")
        return value



class WorkAssignmentCompleteRequest(BaseModel):
    """Optional information submitted when completing assigned work."""

    model_config = ConfigDict(extra="forbid")

    completion_note: str | None = None

    @field_validator("completion_note")
    @classmethod
    def validate_completion_note(cls, value):
        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError(
                    "completion_note cannot contain only whitespace"
                )

        return value




class WorkAssignmentResponse(BaseModel):
    success: bool = True
    assignment: WorkAssignmentRecord


class WorkAssignmentListResponse(BaseModel):
    success: bool = True
    count: int
    assignments: list[WorkAssignmentRecord]

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------


def get_work_assignment_service(request: Request) -> WorkAssignmentService:
    return request.app.state.work_assignment_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_WORK_ASSIGNMENT_ERROR_STATUS = {
    "Staff member not found": status.HTTP_404_NOT_FOUND,
    "Work assignment not found": status.HTTP_404_NOT_FOUND,
    "Assignment does not exist in repository": status.HTTP_404_NOT_FOUND,
    "Cannot assign inactive staff": status.HTTP_409_CONFLICT,
    "Cannot assign staff to a terminal task": status.HTTP_409_CONFLICT,
    "Staff member already has an active assignment": status.HTTP_409_CONFLICT,
    "Active assignments must have exactly one lead": status.HTTP_409_CONFLICT,
    "Work assignment has already been removed": status.HTTP_409_CONFLICT,
    (
        "Cannot remove the lead while other active assignments exist. "
        "Designate another lead first."
    ): status.HTTP_409_CONFLICT,
    "Cannot designate lead for a terminal task": status.HTTP_409_CONFLICT,
    "No active assignments found": status.HTTP_409_CONFLICT,
    "Staff member must have an active assignment": status.HTTP_409_CONFLICT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "staff_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "task_id must be a valid UUID": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "assignment_id must be a valid UUID": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Assignment identity and ownership cannot be changed": status.HTTP_409_CONFLICT,

    "Removed assignments cannot be started": status.HTTP_409_CONFLICT,
    "Only assigned work can be started": status.HTTP_409_CONFLICT,
    "Removed assignments cannot be completed": status.HTTP_409_CONFLICT,
    "Only in-progress assignments can be completed": status.HTTP_409_CONFLICT,
    "Completed assignments cannot be removed": status.HTTP_409_CONFLICT,

        # Individual assignment lifecycle
    "Only assigned work can be started": status.HTTP_409_CONFLICT,

    "Only in-progress assignments can be completed": (
        status.HTTP_409_CONFLICT
    ),

    "Removed assignments cannot be started": (
        status.HTTP_409_CONFLICT
    ),

    "Removed assignments cannot be completed": (
        status.HTTP_409_CONFLICT
    ),

    (
        "Cannot start an assignment for a task that "
        "is awaiting verification or is terminal"
    ): status.HTTP_409_CONFLICT,

    (
        "Cannot complete an assignment for a task that "
        "is awaiting verification or is terminal"
    ): status.HTTP_409_CONFLICT,

    "Completion note cannot contain only whitespace": (
        status.HTTP_422_UNPROCESSABLE_CONTENT
    ),

    "Operational task does not exist within this tenant": (
        status.HTTP_404_NOT_FOUND
    ),
}


def _raise_work_assignment_value_error(error: ValueError) -> NoReturn:
    """Translate known domain errors without masking unexpected ValueErrors."""

    message = str(error)
    http_status = _WORK_ASSIGNMENT_ERROR_STATUS.get(message)

    if http_status is None and message.startswith("Assignment with ID ") and message.endswith(
        " already exists"
    ):
        http_status = status.HTTP_409_CONFLICT

    if http_status is None:
        raise error

    raise HTTPException(status_code=http_status, detail=message) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Work Assignment routes
# -----------------------------------------------------------------------------

work_assignment_router = APIRouter(
    prefix="/{business_id}/{client_id}/work-assignments",
    tags=["Work Assignments"],
)


@work_assignment_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkAssignmentResponse,
)
def assign_staff_to_task(
    business_id: str,
    client_id: str,
    request_data: WorkAssignmentCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignment = work_assignment_service.assign_staff(
            task_id=request_data.task_id,
            business_id=business_id,
            client_id=client_id,
            staff_id=request_data.staff_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {"success": True, "assignment": assignment}


@work_assignment_router.post(
    "/tasks/{task_id}/lead",
    response_model=WorkAssignmentResponse,
)
def designate_task_lead(
    business_id: str,
    client_id: str,
    task_id: UUID,
    request_data: WorkAssignmentLeadRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignment = work_assignment_service.designate_lead(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            staff_id=request_data.staff_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {"success": True, "assignment": assignment}


@work_assignment_router.post(
    "/{assignment_id}/remove",
    response_model=WorkAssignmentResponse,
)
def remove_work_assignment(
    business_id: str,
    client_id: str,
    assignment_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignment = work_assignment_service.remove_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {"success": True, "assignment": assignment}


# Read/list routes are intentionally not exposed yet. The current
# get_task_assignments() and get_staff_assignments() service methods do not
# accept ActorContext and do not perform authorization. They must be secured
# at the service boundary before an API route can safely expose them.

@work_assignment_router.post(
    "/{assignment_id}/start",
    response_model=WorkAssignmentResponse,
)
def start_work_assignment(
    business_id: str,
    client_id: str,
    assignment_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    """
    Start an individual staff assignment.
    """

    try:
        assignment = work_assignment_service.start_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "assignment": assignment,
    }


@work_assignment_router.post(
    "/{assignment_id}/complete",
    response_model=WorkAssignmentResponse,
)
def complete_work_assignment(
    business_id: str,
    client_id: str,
    assignment_id: UUID,
    request_data: WorkAssignmentCompleteRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    """
    Submit an individual staff assignment as completed.
    """

    try:
        assignment = work_assignment_service.complete_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            completion_note=request_data.completion_note,
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "assignment": assignment,
    }





@work_assignment_router.get(
    "/tasks/{task_id}",
    response_model=WorkAssignmentListResponse,
)
def list_task_assignments(
    business_id: str,
    client_id: str,
    task_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignments = work_assignment_service.get_task_assignments(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "count": len(assignments),
        "assignments": assignments,
    }





@work_assignment_router.get(
    "/my",
    response_model=StaffWorkItemsResponse,
)
def get_my_work_items(
    business_id: str,
    client_id: str,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        work_items = work_assignment_service.get_my_work_items(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "work_items": work_items,
    }


@work_assignment_router.post(
    "/{assignment_id}/start",
    response_model=WorkAssignmentResponse,
)
def start_work_assignment(
    business_id: str,
    client_id: str,
    assignment_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignment = work_assignment_service.start_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "assignment": assignment,
    }


@work_assignment_router.post(
    "/{assignment_id}/complete",
    response_model=WorkAssignmentResponse,
)
def complete_work_assignment(
    business_id: str,
    client_id: str,
    assignment_id: UUID,
    request_data: WorkAssignmentCompletionRequest | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    work_assignment_service: WorkAssignmentService = Depends(
        get_work_assignment_service
    ),
):
    try:
        assignment = work_assignment_service.complete_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            completion_note=(
                request_data.completion_note
                if request_data is not None
                else None
            ),
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_work_assignment_value_error(exc)

    return {
        "success": True,
        "assignment": assignment,
    }