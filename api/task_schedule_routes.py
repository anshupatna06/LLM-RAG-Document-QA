from datetime import date, time
from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    ValidationError,
    field_validator,
)

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.operational_tasks import TaskPriority
from agent.task_schedule_service import TaskScheduleService
from agent.task_schedules import (
    ScheduleFrequency,
    TaskScheduleRecord,
    Weekday,
)
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------


class TaskScheduleCreateRequest(BaseModel):
    """Client-controlled configuration for a new recurring task schedule."""

    model_config = ConfigDict(extra="forbid")

    name: str
    department_id: UUID
    frequency: ScheduleFrequency
    run_at: time
    timezone: str
    start_date: date

    requires_verification: StrictBool = False
    room_id: UUID | None = None
    location_id: UUID | None = None
    description: str | None = None
    priority: TaskPriority = TaskPriority.NORMAL
    interval_value: int | None = None
    days_of_week: tuple[Weekday, ...] = ()
    day_of_month: int | None = None
    end_date: date | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name cannot be empty")
        return value

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("timezone")
    @classmethod
    def normalize_timezone(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("timezone cannot be empty")
        return value


class TaskScheduleUpdateRequest(BaseModel):
    """Partial update schema; omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    description: str | None = None
    department_id: UUID | None = None
    room_id: UUID | None = None
    location_id: UUID | None = None
    priority: TaskPriority | None = None
    requires_verification: StrictBool | None = None
    frequency: ScheduleFrequency | None = None
    interval_value: int | None = None
    days_of_week: tuple[Weekday, ...] | None = None
    day_of_month: int | None = None
    run_at: time | None = None
    timezone: str | None = None
    start_date: date | None = None
    end_date: date | None = None

    @field_validator(
        "name",
        "department_id",
        "priority",
        "requires_verification",
        "frequency",
        "days_of_week",
        "run_at",
        "timezone",
        "start_date",
        mode="before",
    )
    @classmethod
    def reject_null_for_non_nullable_fields(cls, value):
        if value is None:
            raise ValueError("This field cannot be null")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name cannot be empty")
        return value

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("timezone")
    @classmethod
    def normalize_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("timezone cannot be empty")
        return value


class TaskScheduleResponse(BaseModel):
    success: bool = True
    schedule: TaskScheduleRecord


class TaskScheduleListResponse(BaseModel):
    success: bool = True
    count: int
    schedules: list[TaskScheduleRecord]


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------


def get_task_schedule_service(request: Request) -> TaskScheduleService:
    return request.app.state.task_schedule_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------

_TASK_SCHEDULE_ERROR_STATUS = {
    "Task schedule does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "Room does not exist within this tenant": status.HTTP_404_NOT_FOUND,
    "No future occurrence exists within the schedule date range": status.HTTP_409_CONFLICT,
    "Inactive locations cannot receive new schedules": status.HTTP_409_CONFLICT,
    "No schedule updates were provided": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "business_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "client_id cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "A schedule cannot target both a room and a location": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "name cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "timezone cannot be empty": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "Invalid IANA timezone": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "run_at must be a local time without timezone information": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "end_date cannot be earlier than start_date": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "interval_value must be at least 1": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "day_of_month must be between 1 and 31": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "DAILY schedules cannot define interval_value": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "DAILY schedules cannot define weekday or monthly rules": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "WEEKLY schedules require at least one weekday": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "days_of_week cannot contain duplicates": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "WEEKLY schedules cannot define interval_value or day_of_month": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "MONTHLY schedules require day_of_month": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "MONTHLY schedules cannot define interval_value or days_of_week": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "CUSTOM_INTERVAL schedules require interval_value": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "CUSTOM_INTERVAL schedules cannot define weekday or monthly rules": status.HTTP_422_UNPROCESSABLE_CONTENT,
}


def _raise_task_schedule_value_error(error: ValueError) -> NoReturn:
    """Translate recognized domain validation errors; preserve unexpected errors."""

    if isinstance(error, ValidationError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=error.errors(),
        ) from error

    message = str(error)
    http_status = _TASK_SCHEDULE_ERROR_STATUS.get(message)

    if http_status is None:
        # DepartmentService validation messages are owned by that service. Keep
        # their not-found / inactive distinction without exposing arbitrary text.
        lowered = message.lower()
        if "department" in lowered and ("not found" in lowered or "does not exist" in lowered):
            http_status = status.HTTP_404_NOT_FOUND
        elif "department" in lowered and "inactive" in lowered:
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
# Task Schedule routes
# -----------------------------------------------------------------------------

task_schedule_router = APIRouter(
    prefix="/{business_id}/{client_id}/task-schedules",
    tags=["Task Schedules"],
)


@task_schedule_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=TaskScheduleResponse,
)
def create_task_schedule(
    business_id: str,
    client_id: str,
    request_data: TaskScheduleCreateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    try:
        schedule = task_schedule_service.create_schedule(
            business_id=business_id,
            client_id=client_id,
            name=request_data.name,
            department_id=request_data.department_id,
            frequency=request_data.frequency,
            run_at=request_data.run_at,
            timezone=request_data.timezone,
            start_date=request_data.start_date,
            actor_context=actor_context,
            requires_verification=request_data.requires_verification,
            room_id=request_data.room_id,
            location_id=request_data.location_id,
            description=request_data.description,
            priority=request_data.priority,
            interval_value=request_data.interval_value,
            days_of_week=request_data.days_of_week,
            day_of_month=request_data.day_of_month,
            end_date=request_data.end_date,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {"success": True, "schedule": schedule}


@task_schedule_router.get(
    "",
    response_model=TaskScheduleListResponse,
)
def list_task_schedules(
    business_id: str,
    client_id: str,
    include_inactive: bool = True,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    try:
        schedules = task_schedule_service.list_schedules(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            include_inactive=include_inactive,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {
        "success": True,
        "count": len(schedules),
        "schedules": schedules,
    }


@task_schedule_router.get(
    "/{schedule_id}",
    response_model=TaskScheduleResponse,
)
def get_task_schedule(
    business_id: str,
    client_id: str,
    schedule_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    try:
        schedule = task_schedule_service.get_schedule(
            schedule_id=schedule_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {"success": True, "schedule": schedule}


@task_schedule_router.patch(
    "/{schedule_id}",
    response_model=TaskScheduleResponse,
)
def update_task_schedule(
    business_id: str,
    client_id: str,
    schedule_id: UUID,
    request_data: TaskScheduleUpdateRequest,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    # exclude_unset preserves PATCH semantics: omitted values are not passed to
    # the service, while explicit null remains available for nullable fields.
    changes = request_data.model_dump(exclude_unset=True)

    try:
        schedule = task_schedule_service.update_schedule(
            schedule_id=schedule_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            **changes,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {"success": True, "schedule": schedule}


@task_schedule_router.post(
    "/{schedule_id}/activate",
    response_model=TaskScheduleResponse,
)
def activate_task_schedule(
    business_id: str,
    client_id: str,
    schedule_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    try:
        schedule = task_schedule_service.activate_schedule(
            schedule_id=schedule_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {"success": True, "schedule": schedule}


@task_schedule_router.post(
    "/{schedule_id}/deactivate",
    response_model=TaskScheduleResponse,
)
def deactivate_task_schedule(
    business_id: str,
    client_id: str,
    schedule_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    task_schedule_service: TaskScheduleService = Depends(get_task_schedule_service),
):
    try:
        schedule = task_schedule_service.deactivate_schedule(
            schedule_id=schedule_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )
    except AuthorizationError:
        _raise_forbidden()
    except ValueError as exc:
        _raise_task_schedule_value_error(exc)

    return {"success": True, "schedule": schedule}


# Runner-only capabilities are intentionally not exposed here. In particular,
# list_active_schedules_for_runner() and advance_schedule() require the private
# SchedulerCapability and are invoked only by the internal scheduler workflow.
