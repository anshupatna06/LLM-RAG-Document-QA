
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.staff import StaffRole
from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)
from api.dependencies import get_authenticated_actor
from api.task_schedule_occurrence_routes import (
    get_task_schedule_occurrence_service,
    task_schedule_occurrence_router,
)


BUSINESS_ID = "business-123"
CLIENT_ID = "client-456"

OCCURRENCE_ID = UUID(
    "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
)

SCHEDULE_ID = UUID(
    "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
)

TASK_ID = UUID(
    "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
)

OTHER_SCHEDULE_ID = UUID(
    "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
)

NOW = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def make_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-001",
        user_id="user-001",
        staff_id="staff-001",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_occurrence(
    *,
    occurrence_id=OCCURRENCE_ID,
    schedule_id=SCHEDULE_ID,
    status=TaskScheduleOccurrenceStatus.PENDING,
    attempt_count=0,
    task_id=None,
    failure_reason=None,
    skip_reason=None,
    last_attempt_at=None,
    generated_at=None,
):
    """
    Build an occurrence record for route response tests.

    model_construct is used here to keep these tests focused on routing.
    Domain model validation is covered separately by model/service tests.
    """

    return TaskScheduleOccurrenceRecord.model_construct(
        occurrence_id=occurrence_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        schedule_id=schedule_id,
        scheduled_for=NOW,
        status=status,
        attempt_count=attempt_count,
        task_id=task_id,
        last_attempt_at=last_attempt_at,
        generated_at=generated_at,
        failure_reason=failure_reason,
        skip_reason=skip_reason,
        created_at=NOW,
        updated_at=NOW,
    )


def occurrence_url(path=""):
    return (
        f"/{BUSINESS_ID}/{CLIENT_ID}"
        f"/task-schedule-occurrences{path}"
    )


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def actor_context():
    return make_actor()


@pytest.fixture
def occurrence_service():
    return MagicMock()


@pytest.fixture
def app(actor_context, occurrence_service):
    application = FastAPI()

    application.include_router(task_schedule_occurrence_router)

    application.dependency_overrides[get_authenticated_actor] = (
        lambda: actor_context
    )

    application.dependency_overrides[
        get_task_schedule_occurrence_service
    ] = lambda: occurrence_service

    return application


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# -----------------------------------------------------------------------------
# List occurrences
# -----------------------------------------------------------------------------


def test_list_occurrences_returns_records_and_count(
    client,
    occurrence_service,
    actor_context,
):
    occurrences = [
        make_occurrence(),
        make_occurrence(
            occurrence_id=UUID(
                "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
            ),
            schedule_id=OTHER_SCHEDULE_ID,
        ),
    ]

    occurrence_service.list_occurrences.return_value = occurrences

    response = client.get(occurrence_url())

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["count"] == 2
    assert len(body["occurrences"]) == 2

    occurrence_service.list_occurrences.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        schedule_id=None,
        status=None,
    )


def test_list_occurrences_passes_schedule_filter(
    client,
    occurrence_service,
    actor_context,
):
    occurrence = make_occurrence()

    occurrence_service.list_occurrences.return_value = [occurrence]

    response = client.get(
        occurrence_url(f"?schedule_id={SCHEDULE_ID}")
    )

    assert response.status_code == 200
    assert response.json()["count"] == 1

    occurrence_service.list_occurrences.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        schedule_id=SCHEDULE_ID,
        status=None,
    )


# def test_list_occurrences_passes_status_filter(
#     client,
#     occurrence_service,
#     actor_context,
# ):
#     failed_occurrence = make_occurrence(
#         status=TaskScheduleOccurrenceStatus.FAILED,
#         attempt_count=1,
#         failure_reason="Task generation failed",
#     )

#     occurrence_service.list_occurrences.return_value = [
#         failed_occurrence
#     ]

#     response = client.get(
#         occurrence_url("?occurrence_status=failed")
#     )

#     print("STATUS:", response.status_code)
#     print("BODY:", response.json())

#     assert response.status_code == 200
#     assert response.json()["count"] == 1

#     occurrence_service.list_occurrences.assert_called_once_with(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=actor_context,
#         schedule_id=None,
#         status=TaskScheduleOccurrenceStatus.FAILED,
#     )


def test_list_occurrences_passes_both_filters(
    client,
    occurrence_service,
    actor_context,
):
    occurrence_service.list_occurrences.return_value = []

    response = client.get(
        occurrence_url(
            f"?schedule_id={SCHEDULE_ID}"
            "&occurrence_status=failed"
        )
    )


    assert response.status_code == 200
    assert response.json()["count"] == 0

    occurrence_service.list_occurrences.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        schedule_id=SCHEDULE_ID,
        status=TaskScheduleOccurrenceStatus.FAILED,
    )


def test_list_occurrences_returns_empty_collection(
    client,
    occurrence_service,
):
    occurrence_service.list_occurrences.return_value = []

    response = client.get(occurrence_url())

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["count"] == 0
    assert response.json()["occurrences"] == []


def test_list_occurrences_maps_authorization_error_to_403(
    client,
    occurrence_service,
):
    occurrence_service.list_occurrences.side_effect = (
        AuthorizationError()
    )

    response = client.get(occurrence_url())

    assert response.status_code == 403


def test_list_occurrences_rejects_invalid_schedule_uuid(
    client,
    occurrence_service,
):
    response = client.get(
        occurrence_url("?schedule_id=not-a-uuid")
    )

    assert response.status_code == 422
    occurrence_service.list_occurrences.assert_not_called()


def test_list_occurrences_rejects_invalid_status(
    client,
    occurrence_service,
):
    response = client.get(
        occurrence_url("?occurrence_status=UNKNOWN")
    )

    assert response.status_code == 422
    occurrence_service.list_occurrences.assert_not_called()


# -----------------------------------------------------------------------------
# Get occurrence
# -----------------------------------------------------------------------------


def test_get_occurrence_returns_record(
    client,
    occurrence_service,
    actor_context,
):
    occurrence = make_occurrence()

    occurrence_service.get_occurrence.return_value = occurrence

    response = client.get(
        occurrence_url(f"/{OCCURRENCE_ID}")
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["occurrence"]["occurrence_id"] == str(
        OCCURRENCE_ID
    )
    assert body["occurrence"]["schedule_id"] == str(
        SCHEDULE_ID
    )

    occurrence_service.get_occurrence.assert_called_once_with(
        occurrence_id=OCCURRENCE_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_get_occurrence_maps_authorization_error_to_403(
    client,
    occurrence_service,
):
    occurrence_service.get_occurrence.side_effect = (
        AuthorizationError()
    )

    response = client.get(
        occurrence_url(f"/{OCCURRENCE_ID}")
    )

    assert response.status_code == 403


def test_get_occurrence_maps_missing_occurrence_to_404(
    client,
    occurrence_service,
):
    occurrence_service.get_occurrence.side_effect = ValueError(
        "Occurrence does not exist within this tenant"
    )

    response = client.get(
        occurrence_url(f"/{OCCURRENCE_ID}")
    )

    assert response.status_code == 404


def test_get_occurrence_rejects_invalid_occurrence_uuid(
    client,
    occurrence_service,
):
    response = client.get(
        occurrence_url("/not-a-uuid")
    )

    assert response.status_code == 422
    occurrence_service.get_occurrence.assert_not_called()


# -----------------------------------------------------------------------------
# Retry occurrence
# -----------------------------------------------------------------------------


def test_retry_occurrence_returns_updated_record(
    client,
    occurrence_service,
    actor_context,
):
    retried_occurrence = make_occurrence(
        status=TaskScheduleOccurrenceStatus.PENDING,
        attempt_count=1,
        task_id=None,
        failure_reason=None,
        skip_reason=None,
    )

    occurrence_service.retry_occurrence.return_value = (
        retried_occurrence
    )

    response = client.post(
        occurrence_url(f"/{OCCURRENCE_ID}/retry")
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["occurrence"]["occurrence_id"] == str(
        OCCURRENCE_ID
    )
    assert body["occurrence"]["status"] == "pending"
    assert body["occurrence"]["failure_reason"] is None

    occurrence_service.retry_occurrence.assert_called_once_with(
        occurrence_id=OCCURRENCE_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_retry_occurrence_maps_authorization_error_to_403(
    client,
    occurrence_service,
):
    occurrence_service.retry_occurrence.side_effect = (
        AuthorizationError()
    )

    response = client.post(
        occurrence_url(f"/{OCCURRENCE_ID}/retry")
    )

    assert response.status_code == 403


def test_retry_occurrence_maps_non_failed_state_to_409(
    client,
    occurrence_service,
):
    occurrence_service.retry_occurrence.side_effect = ValueError(
        "Only failed occurrences can be retried"
    )

    response = client.post(
        occurrence_url(f"/{OCCURRENCE_ID}/retry")
    )

    assert response.status_code == 409


def test_retry_occurrence_maps_missing_occurrence_to_404(
    client,
    occurrence_service,
):
    occurrence_service.retry_occurrence.side_effect = ValueError(
        "Occurrence does not exist within this tenant"
    )

    response = client.post(
        occurrence_url(f"/{OCCURRENCE_ID}/retry")
    )

    assert response.status_code == 404


def test_retry_occurrence_rejects_invalid_occurrence_uuid(
    client,
    occurrence_service,
):
    response = client.post(
        occurrence_url("/not-a-uuid/retry")
    )

    assert response.status_code == 422
    occurrence_service.retry_occurrence.assert_not_called()


# -----------------------------------------------------------------------------
# Public API boundary
# -----------------------------------------------------------------------------


def test_scheduler_only_operations_are_not_exposed(
    app,
):
    exposed_paths = {
        route.path
        for route in app.routes
        if hasattr(route, "path")
    }

    assert not any(
        "create_occurrence" in path
        or "mark_as_generated" in path
        or "mark_as_failed" in path
        or "mark_as_skipped" in path
        or "get_occurrence_by_schedule_and_time" in path
        for path in exposed_paths
    )


def test_occurrence_routes_do_not_expose_scheduler_capability(
    app,
):
    openapi = app.openapi()

    occurrence_paths = {
        path: operations
        for path, operations in openapi["paths"].items()
        if "task-schedule-occurrences" in path
    }

    assert occurrence_paths

    for operations in occurrence_paths.values():
        for operation in operations.values():
            parameters = operation.get("parameters", [])

            parameter_names = {
                parameter["name"]
                for parameter in parameters
            }

            assert "scheduler_capability" not in parameter_names
