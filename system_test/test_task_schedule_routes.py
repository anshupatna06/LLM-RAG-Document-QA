from datetime import date, datetime, time, timedelta, timezone
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.operational_tasks import TaskPriority
from agent.staff import StaffRole
from agent.task_schedules import ScheduleFrequency, TaskScheduleRecord, Weekday
from api.dependencies import get_authenticated_actor
from api.task_schedule_routes import (
    get_task_schedule_service,
    task_schedule_router,
)


BUSINESS_ID = "business-123"
CLIENT_ID = "client-456"
SCHEDULE_ID = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
DEPARTMENT_ID = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
ROOM_ID = UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
LOCATION_ID = UUID("dddddddd-dddd-4ddd-8ddd-dddddddddddd")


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


def make_schedule(
    *,
    schedule_id=SCHEDULE_ID,
    is_active=True,
    frequency=ScheduleFrequency.DAILY,
    next_run_at=None,
):
    now = datetime.now(timezone.utc)
    return TaskScheduleRecord(
        schedule_id=schedule_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        name="Daily room inspection",
        description="Inspect assigned rooms",
        department_id=DEPARTMENT_ID,
        room_id=ROOM_ID,
        location_id=None,
        priority=TaskPriority.NORMAL,
        requires_verification=False,
        frequency=frequency,
        interval_value=None,
        days_of_week=(),
        day_of_month=None,
        run_at=time(9, 30),
        timezone="Asia/Kolkata",
        start_date=date.today(),
        end_date=None,
        next_run_at=next_run_at or now + timedelta(days=1),
        is_active=is_active,
        created_by_id="staff-001",
        created_at=now,
        updated_at=now,
    )


def schedule_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/task-schedules{path}"


def create_payload(**overrides):
    payload = {
        "name": "  Daily room inspection  ",
        "department_id": str(DEPARTMENT_ID),
        "frequency": "daily",
        "run_at": "09:30:00",
        "timezone": " Asia/Kolkata ",
        "start_date": date.today().isoformat(),
        "room_id": str(ROOM_ID),
        "requires_verification": False,
        "priority": "normal",
    }
    payload.update(overrides)
    return payload


@pytest.fixture

def actor_context():
    return make_actor()


@pytest.fixture

def task_schedule_service():
    return MagicMock()


@pytest.fixture

def app(actor_context, task_schedule_service):
    application = FastAPI()
    application.include_router(task_schedule_router)
    application.dependency_overrides[get_authenticated_actor] = lambda: actor_context
    application.dependency_overrides[get_task_schedule_service] = (
        lambda: task_schedule_service
    )
    return application


@pytest.fixture

def client(app):
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


def test_create_schedule_returns_201_and_passes_client_fields_to_service(
    client, task_schedule_service, actor_context
):
    schedule = make_schedule()
    task_schedule_service.create_schedule.return_value = schedule

    response = client.post(schedule_url(), json=create_payload())

    assert response.status_code == 201
    assert response.json()["success"] is True
    assert response.json()["schedule"]["schedule_id"] == str(SCHEDULE_ID)

    task_schedule_service.create_schedule.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        name="Daily room inspection",
        department_id=DEPARTMENT_ID,
        frequency=ScheduleFrequency.DAILY,
        run_at=time(9, 30),
        timezone="Asia/Kolkata",
        start_date=date.today(),
        actor_context=actor_context,
        requires_verification=False,
        room_id=ROOM_ID,
        location_id=None,
        description=None,
        priority=TaskPriority.NORMAL,
        interval_value=None,
        days_of_week=(),
        day_of_month=None,
        end_date=None,
    )


def test_create_rejects_server_controlled_fields(client, task_schedule_service):
    response = client.post(
        schedule_url(),
        json=create_payload(created_by_id="attacker", is_active=False),
    )

    assert response.status_code == 422
    task_schedule_service.create_schedule.assert_not_called()


def test_create_maps_conflicting_targets_to_422(client, task_schedule_service):
    task_schedule_service.create_schedule.side_effect = ValueError(
        "A schedule cannot target both a room and a location"
    )

    response = client.post(
        schedule_url(),
        json=create_payload(location_id=str(LOCATION_ID)),
    )

    assert response.status_code == 422
    kwargs = task_schedule_service.create_schedule.call_args.kwargs
    assert kwargs["room_id"] == ROOM_ID
    assert kwargs["location_id"] == LOCATION_ID


def test_create_maps_authorization_error_to_403(client, task_schedule_service):
    task_schedule_service.create_schedule.side_effect = AuthorizationError()

    response = client.post(schedule_url(), json=create_payload())

    assert response.status_code == 403


# ---------------------------------------------------------------------------
# List and retrieve
# ---------------------------------------------------------------------------


def test_list_schedules_returns_count_and_passes_include_inactive(
    client, task_schedule_service, actor_context
):
    records = [make_schedule(), make_schedule(schedule_id=UUID(
        "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
    ))]
    task_schedule_service.list_schedules.return_value = records

    response = client.get(schedule_url("?include_inactive=false"))

    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["schedules"]) == 2
    task_schedule_service.list_schedules.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        include_inactive=False,
    )


def test_get_schedule_passes_tenant_and_actor_context(
    client, task_schedule_service, actor_context
):
    task_schedule_service.get_schedule.return_value = make_schedule()

    response = client.get(schedule_url(f"/{SCHEDULE_ID}"))

    assert response.status_code == 200
    assert response.json()["schedule"]["schedule_id"] == str(SCHEDULE_ID)
    task_schedule_service.get_schedule.assert_called_once_with(
        schedule_id=SCHEDULE_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_get_schedule_maps_missing_schedule_to_404(client, task_schedule_service):
    task_schedule_service.get_schedule.side_effect = ValueError(
        "Task schedule does not exist within this tenant"
    )

    response = client.get(schedule_url(f"/{SCHEDULE_ID}"))

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Partial update
# ---------------------------------------------------------------------------


def test_patch_schedule_passes_only_supplied_fields(
    client, task_schedule_service, actor_context
):
    task_schedule_service.update_schedule.return_value = make_schedule()

    response = client.patch(
        schedule_url(f"/{SCHEDULE_ID}"),
        json={"name": "Updated inspection", "description": None},
    )

    assert response.status_code == 200
    task_schedule_service.update_schedule.assert_called_once_with(
        schedule_id=SCHEDULE_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        name="Updated inspection",
        description=None,
    )


def test_patch_schedule_rejects_null_for_non_nullable_fields(
    client, task_schedule_service
):
    response = client.patch(
        schedule_url(f"/{SCHEDULE_ID}"),
        json={"name": None},
    )

    assert response.status_code == 422
    task_schedule_service.update_schedule.assert_not_called()


def test_patch_schedule_rejects_server_controlled_fields(
    client, task_schedule_service
):
    response = client.patch(
        schedule_url(f"/{SCHEDULE_ID}"),
        json={"is_active": False, "next_run_at": None},
    )

    assert response.status_code == 422
    task_schedule_service.update_schedule.assert_not_called()


def test_patch_empty_object_maps_to_422(client, task_schedule_service):
    task_schedule_service.update_schedule.side_effect = ValueError(
        "No schedule updates were provided"
    )

    response = client.patch(schedule_url(f"/{SCHEDULE_ID}"), json={})

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Activate / deactivate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("action", "service_method", "is_active"),
    [
        ("activate", "activate_schedule", True),
        ("deactivate", "deactivate_schedule", False),
    ],
)
def test_schedule_activation_actions(
    client,
    task_schedule_service,
    actor_context,
    action,
    service_method,
    is_active,
):
    getattr(task_schedule_service, service_method).return_value = make_schedule(
        is_active=is_active
    )

    response = client.post(schedule_url(f"/{SCHEDULE_ID}/{action}"))

    assert response.status_code == 200
    assert response.json()["schedule"]["is_active"] is is_active
    getattr(task_schedule_service, service_method).assert_called_once_with(
        schedule_id=SCHEDULE_ID,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_deactivate_maps_authorization_error_to_403(client, task_schedule_service):
    task_schedule_service.deactivate_schedule.side_effect = AuthorizationError()

    response = client.post(schedule_url(f"/{SCHEDULE_ID}/deactivate"))

    assert response.status_code == 403
