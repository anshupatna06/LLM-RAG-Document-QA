from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError
from agent.work_assignments import WorkAssignmentRecord
from api.dependencies import get_authenticated_actor
from api.work_assignments_routes import (
    get_work_assignment_service,
    work_assignment_router,
)

BUSINESS_ID = "business-1"
CLIENT_ID = "client-1"
TASK_ID = uuid4()
ASSIGNMENT_ID = uuid4()
STAFF_ID = "staff-123"


def make_actor_context():
    # The router receives this only after the shared authentication and
    # actor-resolution dependency has completed.
    from agent.staff import StaffRole

    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="manager-staff",
        user_id="manager-user",
        staff_id="manager-staff",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_assignment(**overrides):
    now = datetime.now(timezone.utc)
    data = {
        "assignment_id": ASSIGNMENT_ID,
        "business_id": BUSINESS_ID,
        "client_id": CLIENT_ID,
        "task_id": TASK_ID,
        "staff_id": STAFF_ID,
        "is_lead": True,
        "assigned_by_id": "manager-staff",
        "assigned_at": now,
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return WorkAssignmentRecord(**data)


@pytest.fixture
def work_assignment_service():
    return MagicMock()


@pytest.fixture
def client(work_assignment_service):
    app = FastAPI()
    app.include_router(work_assignment_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_work_assignment_service] = (
        lambda: work_assignment_service
    )
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def assignments_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/work-assignments{path}"


def create_payload(**overrides):
    payload = {"task_id": str(TASK_ID), "staff_id": STAFF_ID}
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# CREATE / ASSIGN STAFF
# ---------------------------------------------------------------------------

def test_assign_staff_returns_201_and_passes_service_arguments(
    client, work_assignment_service
):
    work_assignment_service.assign_staff.return_value = make_assignment()

    response = client.post(assignments_url(), json=create_payload())

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["assignment"]["assignment_id"] == str(ASSIGNMENT_ID)
    assert body["assignment"]["task_id"] == str(TASK_ID)

    kwargs = work_assignment_service.assign_staff.call_args.kwargs
    assert kwargs["task_id"] == TASK_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["staff_id"] == STAFF_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_assign_staff_trims_staff_id(client, work_assignment_service):
    work_assignment_service.assign_staff.return_value = make_assignment()

    response = client.post(
        assignments_url(),
        json=create_payload(staff_id="  staff-123  "),
    )

    assert response.status_code == 201
    assert (
        work_assignment_service.assign_staff.call_args.kwargs["staff_id"]
        == STAFF_ID
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"task_id": str(TASK_ID)},
        {"staff_id": STAFF_ID},
        {"task_id": "not-a-uuid", "staff_id": STAFF_ID},
        {"task_id": str(TASK_ID), "staff_id": " "},
        {"task_id": str(TASK_ID), "staff_id": 123},
        {"task_id": str(TASK_ID), "staff_id": STAFF_ID, "is_lead": True},
        {"task_id": str(TASK_ID), "staff_id": STAFF_ID, "assigned_by_id": "x"},
        {"task_id": str(TASK_ID), "staff_id": STAFF_ID, "business_id": "other"},
        {"task_id": str(TASK_ID), "staff_id": STAFF_ID, "unexpected": True},
    ],
)
def test_assign_staff_rejects_invalid_payload(
    client, work_assignment_service, payload
):
    response = client.post(assignments_url(), json=payload)

    assert response.status_code == 422
    work_assignment_service.assign_staff.assert_not_called()


def test_assign_staff_maps_authorization_error_to_403(
    client, work_assignment_service
):
    work_assignment_service.assign_staff.side_effect = AuthorizationError()

    response = client.post(assignments_url(), json=create_payload())

    assert response.status_code == 403
    assert response.json()["detail"] == (
        "You are not authorized to perform this operation."
    )


@pytest.mark.parametrize(
    "message,expected_status",
    [
        ("Staff member not found", 404),
        ("Cannot assign inactive staff", 409),
        ("Cannot assign staff to a terminal task", 409),
        ("Staff member already has an active assignment", 409),
        ("Active assignments must have exactly one lead", 409),
        ("business_id cannot be empty", 422),
        ("client_id cannot be empty", 422),
        ("staff_id cannot be empty", 422),
        ("task_id must be a valid UUID", 422),
        ("Assignment identity and ownership cannot be changed", 409),
        ("Assignment with ID abc already exists", 409),
    ],
)
def test_assign_staff_maps_known_domain_errors(
    client, work_assignment_service, message, expected_status
):
    work_assignment_service.assign_staff.side_effect = ValueError(message)

    response = client.post(assignments_url(), json=create_payload())

    assert response.status_code == expected_status
    assert response.json()["detail"] == message


# ---------------------------------------------------------------------------
# DESIGNATE TASK LEAD
# ---------------------------------------------------------------------------

def test_designate_task_lead_returns_assignment_and_passes_arguments(
    client, work_assignment_service
):
    work_assignment_service.designate_lead.return_value = make_assignment(
        is_lead=True
    )

    response = client.post(
        assignments_url(f"/tasks/{TASK_ID}/lead"),
        json={"staff_id": STAFF_ID},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["assignment"]["is_lead"] is True

    kwargs = work_assignment_service.designate_lead.call_args.kwargs
    assert kwargs["task_id"] == TASK_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["staff_id"] == STAFF_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_designate_task_lead_trims_staff_id(client, work_assignment_service):
    work_assignment_service.designate_lead.return_value = make_assignment()

    response = client.post(
        assignments_url(f"/tasks/{TASK_ID}/lead"),
        json={"staff_id": "  staff-123  "},
    )

    assert response.status_code == 200
    assert (
        work_assignment_service.designate_lead.call_args.kwargs["staff_id"]
        == STAFF_ID
    )


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/tasks/not-a-uuid/lead", {"staff_id": STAFF_ID}),
        (f"/tasks/{TASK_ID}/lead", {}),
        (f"/tasks/{TASK_ID}/lead", {"staff_id": " "}),
        (f"/tasks/{TASK_ID}/lead", {"staff_id": 123}),
        (f"/tasks/{TASK_ID}/lead", {"staff_id": STAFF_ID, "is_lead": True}),
        (f"/tasks/{TASK_ID}/lead", {"staff_id": STAFF_ID, "unexpected": True}),
    ],
)
def test_designate_task_lead_rejects_invalid_request(
    client, work_assignment_service, path, payload
):
    response = client.post(assignments_url(path), json=payload)

    assert response.status_code == 422
    work_assignment_service.designate_lead.assert_not_called()


def test_designate_task_lead_maps_authorization_error_to_403(
    client, work_assignment_service
):
    work_assignment_service.designate_lead.side_effect = AuthorizationError()

    response = client.post(
        assignments_url(f"/tasks/{TASK_ID}/lead"),
        json={"staff_id": STAFF_ID},
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    "message,expected_status",
    [
        ("Cannot designate lead for a terminal task", 409),
        ("No active assignments found", 409),
        ("Active assignments must have exactly one lead", 409),
        ("Staff member must have an active assignment", 409),
        ("Staff member not found", 404),
        ("task_id must be a valid UUID", 422),
    ],
)
def test_designate_task_lead_maps_known_domain_errors(
    client, work_assignment_service, message, expected_status
):
    work_assignment_service.designate_lead.side_effect = ValueError(message)

    response = client.post(
        assignments_url(f"/tasks/{TASK_ID}/lead"),
        json={"staff_id": STAFF_ID},
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == message


# ---------------------------------------------------------------------------
# REMOVE ASSIGNMENT
# ---------------------------------------------------------------------------

def test_remove_assignment_returns_updated_assignment_and_passes_arguments(
    client, work_assignment_service
):
    removed_at = datetime.now(timezone.utc)
    work_assignment_service.remove_assignment.return_value = make_assignment(
        removed_at=removed_at,
        updated_at=removed_at,
    )

    response = client.post(assignments_url(f"/{ASSIGNMENT_ID}/remove"))

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["assignment"]["removed_at"] is not None

    kwargs = work_assignment_service.remove_assignment.call_args.kwargs
    assert kwargs["assignment_id"] == ASSIGNMENT_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_remove_assignment_rejects_invalid_assignment_uuid(
    client, work_assignment_service
):
    response = client.post(assignments_url("/not-a-uuid/remove"))

    assert response.status_code == 422
    work_assignment_service.remove_assignment.assert_not_called()


def test_remove_assignment_maps_authorization_error_to_403(
    client, work_assignment_service
):
    work_assignment_service.remove_assignment.side_effect = AuthorizationError()

    response = client.post(assignments_url(f"/{ASSIGNMENT_ID}/remove"))

    assert response.status_code == 403


@pytest.mark.parametrize(
    "message,expected_status",
    [
        ("Work assignment not found", 404),
        ("Assignment does not exist in repository", 404),
        ("Work assignment has already been removed", 409),
        (
            "Cannot remove the lead while other active assignments exist. "
            "Designate another lead first.",
            409,
        ),
        ("assignment_id must be a valid UUID", 422),
        ("business_id cannot be empty", 422),
        ("client_id cannot be empty", 422),
    ],
)
def test_remove_assignment_maps_known_domain_errors(
    client, work_assignment_service, message, expected_status
):
    work_assignment_service.remove_assignment.side_effect = ValueError(message)

    response = client.post(assignments_url(f"/{ASSIGNMENT_ID}/remove"))

    assert response.status_code == expected_status
    assert response.json()["detail"] == message


# ---------------------------------------------------------------------------
# AUTHENTICATION, ROUTE BOUNDARIES, AND UNEXPECTED ERRORS
# ---------------------------------------------------------------------------

def test_routes_do_not_call_service_when_actor_dependency_rejects_request(
    work_assignment_service,
):
    app = FastAPI()
    app.include_router(work_assignment_router)

    def reject_request():
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    app.dependency_overrides[get_authenticated_actor] = reject_request
    app.dependency_overrides[get_work_assignment_service] = (
        lambda: work_assignment_service
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            f"/{BUSINESS_ID}/{CLIENT_ID}/work-assignments",
            json=create_payload(),
        )

    assert response.status_code == 401
    work_assignment_service.assign_staff.assert_not_called()
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "method,path,payload,service_method",
    [
        ("post", "", create_payload(), "assign_staff"),
        (
            "post",
            f"/tasks/{TASK_ID}/lead",
            {"staff_id": STAFF_ID},
            "designate_lead",
        ),
        ("post", f"/{ASSIGNMENT_ID}/remove", None, "remove_assignment"),
    ],
)
def test_unexpected_value_error_is_not_mapped_to_client_error(
    work_assignment_service, method, path, payload, service_method
):
    getattr(work_assignment_service, service_method).side_effect = ValueError(
        "Unexpected internal failure"
    )

    app = FastAPI()
    app.include_router(work_assignment_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_work_assignment_service] = (
        lambda: work_assignment_service
    )

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = getattr(test_client, method)(
            assignments_url(path),
            **({"json": payload} if payload is not None else {}),
        )

    assert response.status_code == 500
    app.dependency_overrides.clear()


def test_assignment_list_routes_are_not_exposed_yet(
    client, work_assignment_service
):
    # The service's current read methods do not authorize ActorContext.
    assert client.get(assignments_url(f"/tasks/{TASK_ID}")).status_code == 404
    assert client.get(assignments_url(f"/staff/{STAFF_ID}")).status_code == 404
    work_assignment_service.get_task_assignments.assert_not_called()
    work_assignment_service.get_staff_assignments.assert_not_called()
