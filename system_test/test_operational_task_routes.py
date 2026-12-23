from datetime import datetime, timezone
from uuid import UUID, uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.operational_tasks import (
    OperationalTaskRecord,
    OperationalTaskStatus,
    TaskPriority,
    TaskPrioritySource,
    TaskSourceType,
)
from agent.staff import StaffRole
from api.dependencies import get_authenticated_actor
from api.operational_task_routes import (
    get_operational_task_service,
    operational_task_router,
)


BUSINESS_ID = "business-123"
CLIENT_ID = "client-456"
TASK_ID = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
DEPARTMENT_ID = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
ROOM_ID = UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
LOCATION_ID = UUID("dddddddd-dddd-4ddd-8ddd-dddddddddddd")
SERVICE_REQUEST_ID = UUID("eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee")


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-001",
        user_id="user-001",
        staff_id="staff-001",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_role=StaffRole.HOUSEKEEPING_ATTENDANT,
    )


@pytest.fixture
def operational_task_service():
    return MagicMock()


@pytest.fixture
def app(actor_context, operational_task_service):
    application = FastAPI()
    application.include_router(operational_task_router)
    application.dependency_overrides[get_authenticated_actor] = (
        lambda: actor_context
    )
    application.dependency_overrides[get_operational_task_service] = (
        lambda: operational_task_service
    )
    return application


@pytest.fixture
def client(app):
    return TestClient(app)


def make_task(
    *,
    task_id=TASK_ID,
    status=OperationalTaskStatus.OPEN,
    requires_verification=False,
    source_type=TaskSourceType.MANUAL,
    source_service_request_id=None,
    completed_at=None,
    completed_by_id=None,
    verified_at=None,
    verified_by_id=None,
    completion_note=None,
    verification_note=None,
):
    now = datetime.now(timezone.utc)
    return OperationalTaskRecord(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=DEPARTMENT_ID,
        room_id=None,
        location_id=None,
        title="Clean guest room",
        description="Prepare the room for arrival",
        priority=TaskPriority.NORMAL,
        priority_source=TaskPrioritySource.SYSTEM,
        requires_verification=requires_verification,
        status=status,
        source_type=source_type,
        source_service_request_id=source_service_request_id,
        source_task_schedule_id=None,
        source_event_id=None,
        source_schedule_occurrence_id=None,
        created_by_type=ActivityActorType.STAFF,
        created_by_id="staff-001",
        created_at=now,
        updated_at=now,
        completed_at=completed_at,
        completed_by_id=completed_by_id,
        completion_note=completion_note,
        verified_at=verified_at,
        verified_by_id=verified_by_id,
        verification_note=verification_note,
    )


def create_payload(**overrides):
    payload = {
        "department_id": str(DEPARTMENT_ID),
        "title": "  Clean guest room  ",
        "requires_verification": False,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Create task
# ---------------------------------------------------------------------------

def test_create_manual_task_returns_201_and_passes_server_controlled_fields(
    client, operational_task_service, actor_context
):
    task = make_task()
    operational_task_service.create_task.return_value = task

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(),
    )

    assert response.status_code == 201
    assert response.json()["success"] is True
    assert response.json()["task"]["task_id"] == str(TASK_ID)

    operational_task_service.create_task.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=DEPARTMENT_ID,
        title="Clean guest room",
        actor_context=actor_context,
        requires_verification=False,
        room_id=None,
        location_id=None,
        description=None,
        priority=TaskPriority.NORMAL,
        priority_source=TaskPrioritySource.SYSTEM,
        source_type=TaskSourceType.MANUAL,
        source_service_request_id=None,
    )


def test_create_service_request_task_derives_source_type(
    client, operational_task_service, actor_context
):
    task = make_task(
        source_type=TaskSourceType.SERVICE_REQUEST,
        source_service_request_id=SERVICE_REQUEST_ID,
    )
    operational_task_service.create_task.return_value = task

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(
            source_service_request_id=str(SERVICE_REQUEST_ID),
            priority="high",
            room_id=str(ROOM_ID),
        ),
    )

    assert response.status_code == 201
    operational_task_service.create_task.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=DEPARTMENT_ID,
        title="Clean guest room",
        actor_context=actor_context,
        requires_verification=False,
        room_id=ROOM_ID,
        location_id=None,
        description=None,
        priority=TaskPriority.HIGH,
        priority_source=TaskPrioritySource.SYSTEM,
        source_type=TaskSourceType.SERVICE_REQUEST,
        source_service_request_id=SERVICE_REQUEST_ID,
    )


def test_create_task_passes_location_and_description(
    client, operational_task_service
):
    operational_task_service.create_task.return_value = make_task()

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(
            location_id=str(LOCATION_ID),
            description="  Clean the lobby  ",
        ),
    )

    assert response.status_code == 201
    kwargs = operational_task_service.create_task.call_args.kwargs
    assert kwargs["location_id"] == LOCATION_ID
    assert kwargs["description"] == "Clean the lobby"


@pytest.mark.parametrize(
    "invalid_field",
    [
        "task_id",
        "status",
        "source_type",
        "priority_source",
        "created_by_id",
        "created_by_type",
        "source_task_schedule_id",
        "source_event_id",
        "source_schedule_occurrence_id",
    ],
)
def test_create_rejects_server_controlled_fields(
    client, operational_task_service, invalid_field
):
    payload = create_payload()
    payload[invalid_field] = "client-controlled-value"

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=payload,
    )

    assert response.status_code == 422
    operational_task_service.create_task.assert_not_called()


def test_create_rejects_both_room_and_location(
    client, operational_task_service
):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(
            room_id=str(ROOM_ID),
            location_id=str(LOCATION_ID),
        ),
    )

    assert response.status_code == 422
    operational_task_service.create_task.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"department_id": str(DEPARTMENT_ID), "requires_verification": False},
        create_payload(title="   "),
        create_payload(description="   "),
        create_payload(priority="critical"),
        create_payload(department_id="not-a-uuid"),
        create_payload(room_id="not-a-uuid"),
        create_payload(source_service_request_id="not-a-uuid"),
    ],
)
def test_create_rejects_invalid_payloads(
    client, operational_task_service, payload
):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=payload,
    )

    assert response.status_code == 422
    operational_task_service.create_task.assert_not_called()


@pytest.mark.parametrize(
    ("message", "expected_status"),
    [
        ("Source service request does not exist within this tenant", 404),
        ("Room does not exist within this tenant", 404),
        ("Location does not exist within this tenant", 404),
        ("Department not found", 404),
        ("Inactive departments cannot receive new tasks", 422),
        ("Inactive locations cannot receive new tasks", 422),
        ("business_id cannot be empty", 422),
        ("client_id cannot be empty", 422),
    ],
)
def test_create_translates_known_domain_errors(
    client, operational_task_service, message, expected_status
):
    operational_task_service.create_task.side_effect = ValueError(message)

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(),
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == message


def test_create_maps_authorization_error_to_403(
    client, operational_task_service
):
    operational_task_service.create_task.side_effect = AuthorizationError()

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks",
        json=create_payload(),
    )

    assert response.status_code == 403
    assert response.json()["detail"] == (
        "You are not authorized to perform this operation."
    )


# ---------------------------------------------------------------------------
# Start task
# ---------------------------------------------------------------------------

def test_start_task_returns_updated_task_and_passes_actor(
    client, operational_task_service, actor_context
):
    task = make_task(status=OperationalTaskStatus.IN_PROGRESS)
    operational_task_service.start_task.return_value = task

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/start"
    )

    assert response.status_code == 200
    assert response.json()["task"]["status"] == "in_progress"
    operational_task_service.start_task.assert_called_once_with(
        task_id=TASK_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_start_rejects_invalid_task_uuid(client, operational_task_service):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/not-a-uuid/start"
    )
    assert response.status_code == 422
    operational_task_service.start_task.assert_not_called()


# ---------------------------------------------------------------------------
# Complete task
# ---------------------------------------------------------------------------

def test_complete_task_without_body_passes_none_note(
    client, operational_task_service, actor_context
):
    operational_task_service.complete_task.return_value = make_task(
        status=OperationalTaskStatus.COMPLETED,
        completed_at=datetime.now(timezone.utc),
        completed_by_id=actor_context.actor_id,
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/complete"
    )

    assert response.status_code == 200
    operational_task_service.complete_task.assert_called_once_with(
        task_id=TASK_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note=None,
    )


def test_complete_task_passes_trimmed_completion_note(
    client, operational_task_service, actor_context
):
    operational_task_service.complete_task.return_value = make_task(
        status=OperationalTaskStatus.COMPLETED,
        completed_at=datetime.now(timezone.utc),
        completed_by_id=actor_context.actor_id,
        completion_note="Finished",
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/complete",
        json={"completion_note": "  Finished  "},
    )

    assert response.status_code == 200
    assert operational_task_service.complete_task.call_args.kwargs[
        "completion_note"
    ] == "Finished"


def test_complete_rejects_blank_note(client, operational_task_service):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/complete",
        json={"completion_note": "   "},
    )
    assert response.status_code == 422
    operational_task_service.complete_task.assert_not_called()


# ---------------------------------------------------------------------------
# Submit for verification
# ---------------------------------------------------------------------------

def test_submit_for_verification_passes_completion_note(
    client, operational_task_service, actor_context
):
    operational_task_service.submit_for_verification.return_value = make_task(
        status=OperationalTaskStatus.AWAITING_VERIFICATION,
        requires_verification=True,
        completed_at=datetime.now(timezone.utc),
        completed_by_id=actor_context.actor_id,
        completion_note="Ready for review",
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/submit-for-verification",
        json={"completion_note": "  Ready for review  "},
    )

    assert response.status_code == 200
    operational_task_service.submit_for_verification.assert_called_once_with(
        task_id=TASK_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note="Ready for review",
    )


def test_submit_for_verification_without_body_passes_none_note(
    client, operational_task_service, actor_context
):
    operational_task_service.submit_for_verification.return_value = make_task(
        status=OperationalTaskStatus.AWAITING_VERIFICATION,
        requires_verification=True,
        completed_at=datetime.now(timezone.utc),
        completed_by_id=actor_context.actor_id,
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/submit-for-verification"
    )

    assert response.status_code == 200
    assert operational_task_service.submit_for_verification.call_args.kwargs[
        "completion_note"
    ] is None


# ---------------------------------------------------------------------------
# Verify task
# ---------------------------------------------------------------------------

def test_verify_task_passes_trimmed_verification_note(
    client, operational_task_service, actor_context
):
    completed_at = datetime.now(timezone.utc)
    verified_at = datetime.now(timezone.utc)
    operational_task_service.verify_task.return_value = make_task(
        status=OperationalTaskStatus.COMPLETED,
        requires_verification=True,
        completed_at=completed_at,
        completed_by_id="staff-worker",
        verified_at=verified_at,
        verified_by_id=actor_context.actor_id,
        verification_note="Checked",
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/verify",
        json={"verification_note": "  Checked  "},
    )

    assert response.status_code == 200
    operational_task_service.verify_task.assert_called_once_with(
        task_id=TASK_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        verification_note="Checked",
    )


def test_verify_task_without_body_passes_none_note(
    client, operational_task_service, actor_context
):
    operational_task_service.verify_task.return_value = make_task(
        status=OperationalTaskStatus.COMPLETED,
        requires_verification=True,
        completed_at=datetime.now(timezone.utc),
        completed_by_id="staff-worker",
        verified_at=datetime.now(timezone.utc),
        verified_by_id=actor_context.actor_id,
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/verify"
    )

    assert response.status_code == 200
    assert operational_task_service.verify_task.call_args.kwargs[
        "verification_note"
    ] is None


def test_verify_rejects_blank_verification_note(
    client, operational_task_service
):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/verify",
        json={"verification_note": "   "},
    )
    assert response.status_code == 422
    operational_task_service.verify_task.assert_not_called()


# ---------------------------------------------------------------------------
# Reject verification
# ---------------------------------------------------------------------------

def test_reject_verification_passes_trimmed_reason(
    client, operational_task_service, actor_context
):
    operational_task_service.reject_verification.return_value = make_task(
        status=OperationalTaskStatus.IN_PROGRESS,
        requires_verification=True,
    )

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/reject-verification",
        json={"reason": "  Please redo the bathroom  "},
    )

    assert response.status_code == 200
    operational_task_service.reject_verification.assert_called_once_with(
        task_id=TASK_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        reason="Please redo the bathroom",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"reason": ""},
        {"reason": "   "},
        {"reason": "Needs rework", "extra": "not allowed"},
    ],
)
def test_reject_verification_rejects_invalid_payload(
    client, operational_task_service, payload
):
    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/reject-verification",
        json=payload,
    )
    assert response.status_code == 422
    operational_task_service.reject_verification.assert_not_called()


# ---------------------------------------------------------------------------
# Lifecycle domain errors and authorization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("route_suffix", "service_method", "message", "expected_status"),
    [
        ("start", "start_task", "Only open tasks can be started", 409),
        (
            "complete",
            "complete_task",
            "Only in-progress tasks can be completed",
            409,
        ),
        (
            "complete",
            "complete_task",
            "This task requires verification. Submit it for verification instead.",
            409,
        ),
        (
            "submit-for-verification",
            "submit_for_verification",
            "Only in-progress tasks can be submitted for verification",
            409,
        ),
        (
            "submit-for-verification",
            "submit_for_verification",
            "This task does not require verification",
            409,
        ),
        (
            "verify",
            "verify_task",
            "Only tasks awaiting verification can be verified",
            409,
        ),
        (
            "reject-verification",
            "reject_verification",
            "Only tasks awaiting verification can be rejected",
            409,
        ),
        (
            "reject-verification",
            "reject_verification",
            "Rejection reason is required",
            422,
        ),
        (
            "complete",
            "complete_task",
            "Operational task does not exist within this tenant",
            404,
        ),
    ],
)
def test_lifecycle_routes_translate_domain_errors(
    client,
    operational_task_service,
    route_suffix,
    service_method,
    message,
    expected_status,
):
    method = getattr(operational_task_service, service_method)
    method.side_effect = ValueError(message)

    url = (
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/{route_suffix}"
    )
    payload = {"reason": "Needs rework"} if route_suffix == "reject-verification" else None
    response = client.post(url, json=payload) if payload is not None else client.post(url)

    assert response.status_code == expected_status
    assert response.json()["detail"] == message


@pytest.mark.parametrize(
    ("route_suffix", "service_method"),
    [
        ("start", "start_task"),
        ("complete", "complete_task"),
        ("submit-for-verification", "submit_for_verification"),
        ("verify", "verify_task"),
        ("reject-verification", "reject_verification"),
    ],
)
def test_lifecycle_routes_map_authorization_error_to_403(
    client, operational_task_service, route_suffix, service_method
):
    getattr(operational_task_service, service_method).side_effect = (
        AuthorizationError()
    )

    url = (
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/"
        f"{TASK_ID}/{route_suffix}"
    )
    payload = {"reason": "Needs rework"} if route_suffix == "reject-verification" else None
    response = client.post(url, json=payload) if payload is not None else client.post(url)

    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Authentication dependency and route surface
# ---------------------------------------------------------------------------

def test_authenticated_actor_dependency_failure_is_preserved(
    app, operational_task_service
):
    def reject_actor():
        raise HTTPException(status_code=401, detail="Authentication required.")

    app.dependency_overrides[get_authenticated_actor] = reject_actor
    test_client = TestClient(app)

    response = test_client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/start"
    )

    assert response.status_code == 401
    operational_task_service.start_task.assert_not_called()


def test_routes_do_not_expose_unauthorized_task_read_endpoints(
    client, operational_task_service
):
    response = client.get(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}"
    )
    assert response.status_code == 404
    operational_task_service.get_task.assert_not_called()


def test_unrecognized_value_error_is_not_silently_converted(
    app, operational_task_service
):
    operational_task_service.start_task.side_effect = ValueError(
        "Unexpected internal validation failure"
    )
    test_client = TestClient(app, raise_server_exceptions=False)

    response = test_client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/operational-tasks/{TASK_ID}/start"
    )

    assert response.status_code == 500
