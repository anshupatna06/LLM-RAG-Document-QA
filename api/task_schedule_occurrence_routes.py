
from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)
from agent.task_schedule_occurrence_service import (
    TaskScheduleOccurrenceService,
)
from api.dependencies import get_authenticated_actor


# -----------------------------------------------------------------------------
# Response schemas
# -----------------------------------------------------------------------------


class TaskScheduleOccurrenceResponse(BaseModel):
    success: bool = True
    occurrence: TaskScheduleOccurrenceRecord


class TaskScheduleOccurrenceListResponse(BaseModel):
    success: bool = True
    count: int
    occurrences: list[TaskScheduleOccurrenceRecord]


# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------


def get_task_schedule_occurrence_service(
    request: Request,
) -> TaskScheduleOccurrenceService:
    return request.app.state.task_schedule_occurrence_service


# -----------------------------------------------------------------------------
# Domain error translation
# -----------------------------------------------------------------------------


_TASK_SCHEDULE_OCCURRENCE_ERROR_STATUS = {
    "Occurrence does not exist within this tenant":
        status.HTTP_404_NOT_FOUND,

    "Only failed occurrences can be retried":
        status.HTTP_409_CONFLICT,
}


def _raise_task_schedule_occurrence_value_error(
    error: ValueError,
) -> NoReturn:
    """Translate recognized occurrence errors without masking unexpected ones."""

    message = str(error)

    http_status = _TASK_SCHEDULE_OCCURRENCE_ERROR_STATUS.get(message)

    if http_status is None:
        raise error

    raise HTTPException(
        status_code=http_status,
        detail=message,
    ) from error


def _raise_forbidden() -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You are not authorized to perform this operation.",
    )


# -----------------------------------------------------------------------------
# Task Schedule Occurrence routes
# -----------------------------------------------------------------------------


task_schedule_occurrence_router = APIRouter(
    prefix="/{business_id}/{client_id}/task-schedule-occurrences",
    tags=["Task Schedule Occurrences"],
)


# -----------------------------------------------------------------------------
# LIST OCCURRENCES
# -----------------------------------------------------------------------------


@task_schedule_occurrence_router.get(
    "",
    response_model=TaskScheduleOccurrenceListResponse,
)
def list_task_schedule_occurrences(
    business_id: str,
    client_id: str,
    schedule_id: UUID | None = None,
    occurrence_status: TaskScheduleOccurrenceStatus | None = None,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    occurrence_service: TaskScheduleOccurrenceService = Depends(
        get_task_schedule_occurrence_service
    ),
):
    try:
        occurrences = occurrence_service.list_occurrences(
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            schedule_id=schedule_id,
            status=occurrence_status,
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError as exc:
        _raise_task_schedule_occurrence_value_error(exc)

    return {
        "success": True,
        "count": len(occurrences),
        "occurrences": occurrences,
    }


# -----------------------------------------------------------------------------
# GET SINGLE OCCURRENCE
# -----------------------------------------------------------------------------


@task_schedule_occurrence_router.get(
    "/{occurrence_id}",
    response_model=TaskScheduleOccurrenceResponse,
)
def get_task_schedule_occurrence(
    business_id: str,
    client_id: str,
    occurrence_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    occurrence_service: TaskScheduleOccurrenceService = Depends(
        get_task_schedule_occurrence_service
    ),
):
    try:
        occurrence = occurrence_service.get_occurrence(
            occurrence_id=occurrence_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError as exc:
        _raise_task_schedule_occurrence_value_error(exc)

    return {
        "success": True,
        "occurrence": occurrence,
    }


# -----------------------------------------------------------------------------
# RETRY OCCURRENCE
# -----------------------------------------------------------------------------


@task_schedule_occurrence_router.post(
    "/{occurrence_id}/retry",
    response_model=TaskScheduleOccurrenceResponse,
)
def retry_task_schedule_occurrence(
    business_id: str,
    client_id: str,
    occurrence_id: UUID,
    actor_context: ActorContext = Depends(get_authenticated_actor),
    occurrence_service: TaskScheduleOccurrenceService = Depends(
        get_task_schedule_occurrence_service
    ),
):
    try:
        occurrence = occurrence_service.retry_occurrence(
            occurrence_id=occurrence_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
        )

    except AuthorizationError:
        _raise_forbidden()

    except ValueError as exc:
        _raise_task_schedule_occurrence_value_error(exc)

    return {
        "success": True,
        "occurrence": occurrence,
    }
