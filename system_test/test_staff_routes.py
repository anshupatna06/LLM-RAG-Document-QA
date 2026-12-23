from datetime import datetime, timezone
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError
from agent.staff import StaffRecord, StaffRole
from api.dependencies import get_authenticated_actor
from api.staff_routes import staff_router, get_staff_service

BUSINESS_ID = "business-1"
CLIENT_ID = "client-1"
DEPARTMENT_ID = uuid4()
STAFF_ID = "staff-123"


def make_actor_context():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="manager-staff",
        user_id="manager-user",
        staff_id="manager-staff",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_staff(**overrides):
    now = datetime.now(timezone.utc)
    data = {
        "staff_id": STAFF_ID,
        "user_id": "user-123",
        "business_id": BUSINESS_ID,
        "client_id": CLIENT_ID,
        "full_name": "Aarav Sharma",
        "department_id": DEPARTMENT_ID,
        "role": StaffRole.RECEPTIONIST,
        "email": "aarav@example.com",
        "phone": "+91 9876543210",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return StaffRecord(**data)


@pytest.fixture
def staff_service():
    return MagicMock()


@pytest.fixture
def client(staff_service):
    app = FastAPI()
    app.include_router(staff_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_staff_service] = lambda: staff_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def staff_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/staff{path}"


# CREATE

def test_create_staff_returns_201_and_passes_service_arguments(client, staff_service):
    staff_service.create_staff.return_value = make_staff()
    response = client.post(staff_url(), json={
        "full_name": "Aarav Sharma", "department_id": str(DEPARTMENT_ID),
        "role": "receptionist", "user_id": "user-123",
        "email": "aarav@example.com", "phone": "+91 9876543210",
    })
    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["staff"]["staff_id"] == STAFF_ID
    kwargs = staff_service.create_staff.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["department_id"] == DEPARTMENT_ID
    assert kwargs["role"] == StaffRole.RECEPTIONIST
    assert kwargs["user_id"] == "user-123"
    assert isinstance(kwargs["staff_id"], str) and len(kwargs["staff_id"]) == 36
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_create_staff_normalizes_input(client, staff_service):
    staff_service.create_staff.return_value = make_staff()
    response = client.post(staff_url(), json={
        "full_name": " Aarav Sharma ", "department_id": str(DEPARTMENT_ID),
        "role": "receptionist", "user_id": " user-123 ",
        "email": " AARAV@EXAMPLE.COM ", "phone": " +91 9876543210 ",
    })
    assert response.status_code == 201
    kwargs = staff_service.create_staff.call_args.kwargs
    assert kwargs["full_name"] == "Aarav Sharma"
    assert kwargs["user_id"] == "user-123"
    assert kwargs["email"] == "aarav@example.com"
    assert kwargs["phone"] == "+91 9876543210"


def test_create_staff_converts_blank_contact_fields_to_none(client, staff_service):
    staff_service.create_staff.return_value = make_staff(email=None, phone=None)
    response = client.post(staff_url(), json={
        "full_name": "Aarav Sharma", "department_id": str(DEPARTMENT_ID),
        "role": "receptionist", "email": " ", "phone": " ",
    })
    assert response.status_code == 201
    kwargs = staff_service.create_staff.call_args.kwargs
    assert kwargs["email"] is None and kwargs["phone"] is None


@pytest.mark.parametrize("payload", [
    {},
    {"full_name": "Aarav Sharma"},
    {"department_id": str(DEPARTMENT_ID)},
    {"role": "receptionist"},
    {"full_name": " ", "department_id": str(DEPARTMENT_ID), "role": "receptionist"},
    {"full_name": "Aarav", "department_id": "bad-uuid", "role": "receptionist"},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "bad-role"},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist", "user_id": " "},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist", "email": 123},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist", "phone": 123},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist", "unexpected": 1},
    {"full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist", "staff_id": "client-id"},
])
def test_create_staff_rejects_invalid_payload(client, staff_service, payload):
    assert client.post(staff_url(), json=payload).status_code == 422
    staff_service.create_staff.assert_not_called()


def test_create_staff_maps_authorization_error_to_403(client, staff_service):
    staff_service.create_staff.side_effect = AuthorizationError()
    response = client.post(staff_url(), json={
        "full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist"
    })
    assert response.status_code == 403


@pytest.mark.parametrize("message,code", [
    ("Department not found", 404),
    ("User does not exist", 404),
    ("Inactive departments cannot receive new tasks", 409),
    ("Cannot associate an inactive User", 409),
    ("User already has an active Staff record in this tenant", 409),
    ("Email 'a@example.com' is already registered within this tenant", 409),
    ("Staff with ID 'abc' already exists", 409),
])
def test_create_staff_maps_domain_errors(client, staff_service, message, code):
    staff_service.create_staff.side_effect = ValueError(message)
    response = client.post(staff_url(), json={
        "full_name": "Aarav", "department_id": str(DEPARTMENT_ID), "role": "receptionist"
    })
    assert response.status_code == code
    assert response.json()["detail"] == message


# LIST TENANT STAFF

def test_list_staff_returns_count_and_records(client, staff_service):
    staff_service.list_staff.return_value = [make_staff(), make_staff(staff_id="staff-2")]
    response = client.get(staff_url())
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["count"] == 2
    assert len(response.json()["staff"]) == 2
    kwargs = staff_service.list_staff.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID and kwargs["client_id"] == CLIENT_ID
    assert kwargs["include_inactive"] is True
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_list_staff_passes_include_inactive_false(client, staff_service):
    staff_service.list_staff.return_value = []
    response = client.get(staff_url(), params={"include_inactive": "false"})
    assert response.status_code == 200
    assert staff_service.list_staff.call_args.kwargs["include_inactive"] is False


def test_list_staff_returns_empty_list(client, staff_service):
    staff_service.list_staff.return_value = []
    response = client.get(staff_url())
    assert response.status_code == 200
    assert response.json()["count"] == 0 and response.json()["staff"] == []


def test_list_staff_maps_authorization_error_to_403(client, staff_service):
    staff_service.list_staff.side_effect = AuthorizationError()
    assert client.get(staff_url()).status_code == 403


# LIST DEPARTMENT STAFF

def test_list_department_staff_returns_records(client, staff_service):
    staff_service.list_department_staff.return_value = [make_staff()]
    response = client.get(staff_url(f"/by-department/{DEPARTMENT_ID}"))
    assert response.status_code == 200
    assert response.json()["count"] == 1
    kwargs = staff_service.list_department_staff.call_args.kwargs
    assert kwargs["department_id"] == DEPARTMENT_ID
    assert kwargs["business_id"] == BUSINESS_ID and kwargs["client_id"] == CLIENT_ID
    assert kwargs["include_inactive"] is True
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_list_department_staff_passes_include_inactive_false(client, staff_service):
    staff_service.list_department_staff.return_value = []
    response = client.get(staff_url(f"/by-department/{DEPARTMENT_ID}"), params={"include_inactive": "false"})
    assert response.status_code == 200
    assert staff_service.list_department_staff.call_args.kwargs["include_inactive"] is False


def test_list_department_staff_rejects_invalid_uuid(client, staff_service):
    assert client.get(staff_url("/by-department/not-a-uuid")).status_code == 422
    staff_service.list_department_staff.assert_not_called()


def test_list_department_staff_maps_authorization_error_to_403(client, staff_service):
    staff_service.list_department_staff.side_effect = AuthorizationError()
    assert client.get(staff_url(f"/by-department/{DEPARTMENT_ID}")).status_code == 403


# UPDATE

def test_update_staff_passes_only_supplied_fields(client, staff_service):
    staff_service.update_staff.return_value = make_staff(full_name="Aarav S.")
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={"full_name": "Aarav S."})
    assert response.status_code == 200
    kwargs = staff_service.update_staff.call_args.kwargs
    assert kwargs["staff_id"] == STAFF_ID
    assert kwargs["business_id"] == BUSINESS_ID and kwargs["client_id"] == CLIENT_ID
    assert kwargs["full_name"] == "Aarav S."
    for field in ("department_id", "role", "email", "phone"):
        assert field not in kwargs
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_update_staff_can_clear_email_and_phone(client, staff_service):
    staff_service.update_staff.return_value = make_staff(email=None, phone=None)
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={"email": None, "phone": None})
    assert response.status_code == 200
    kwargs = staff_service.update_staff.call_args.kwargs
    assert kwargs["email"] is None and kwargs["phone"] is None


def test_update_staff_normalizes_mutable_fields(client, staff_service):
    staff_service.update_staff.return_value = make_staff(full_name="Aarav S.", email="new@example.com")
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={
        "full_name": " Aarav S. ", "email": " NEW@EXAMPLE.COM ", "phone": " 999 "
    })
    assert response.status_code == 200
    kwargs = staff_service.update_staff.call_args.kwargs
    assert kwargs["full_name"] == "Aarav S."
    assert kwargs["email"] == "new@example.com"
    assert kwargs["phone"] == "999"


def test_update_staff_accepts_department_and_role_updates(client, staff_service):
    new_department = uuid4()
    staff_service.update_staff.return_value = make_staff(
        department_id=new_department, role=StaffRole.HOUSEKEEPING_ATTENDANT
    )
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={
        "department_id": str(new_department), "role": "housekeeping_attendant"
    })
    assert response.status_code == 200
    kwargs = staff_service.update_staff.call_args.kwargs
    assert kwargs["department_id"] == new_department
    assert kwargs["role"] == StaffRole.HOUSEKEEPING_ATTENDANT


@pytest.mark.parametrize("payload", [
    {}, {"full_name": None}, {"full_name": " "}, {"department_id": None},
    {"department_id": "bad-uuid"}, {"role": None}, {"role": "bad-role"},
    {"email": 123}, {"phone": 123}, {"is_active": False}, {"user_id": "other"},
    {"business_id": "other"}, {"staff_id": "other"}, {"created_at": "2026-01-01T00:00:00Z"},
    {"unexpected": True},
])
def test_update_staff_rejects_invalid_patch(client, staff_service, payload):
    assert client.patch(staff_url(f"/{STAFF_ID}"), json=payload).status_code == 422
    staff_service.update_staff.assert_not_called()


def test_update_staff_maps_authorization_error_to_403(client, staff_service):
    staff_service.update_staff.side_effect = AuthorizationError()
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={"full_name": "Updated"})
    assert response.status_code == 403


def test_update_staff_maps_missing_record_to_404(client, staff_service):
    staff_service.update_staff.side_effect = ValueError("Staff record does not exist")
    response = client.patch(staff_url(f"/{STAFF_ID}"), json={"full_name": "Updated"})
    assert response.status_code == 404


# ACTIVATE / DEACTIVATE

@pytest.mark.parametrize("action,method,active", [
    ("activate", "activate_staff", True), ("deactivate", "deactivate_staff", False)
])
def test_staff_lifecycle_actions_return_updated_record(client, staff_service, action, method, active):
    getattr(staff_service, method).return_value = make_staff(is_active=active)
    response = client.post(staff_url(f"/{STAFF_ID}/{action}"))
    assert response.status_code == 200
    assert response.json()["staff"]["is_active"] is active
    kwargs = getattr(staff_service, method).call_args.kwargs
    assert kwargs["staff_id"] == STAFF_ID
    assert kwargs["business_id"] == BUSINESS_ID and kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


@pytest.mark.parametrize("action,method", [
    ("activate", "activate_staff"), ("deactivate", "deactivate_staff")
])
def test_staff_lifecycle_actions_map_authorization_error_to_403(client, staff_service, action, method):
    getattr(staff_service, method).side_effect = AuthorizationError()
    assert client.post(staff_url(f"/{STAFF_ID}/{action}")).status_code == 403


@pytest.mark.parametrize("action,method", [
    ("activate", "activate_staff"), ("deactivate", "deactivate_staff")
])
def test_staff_lifecycle_actions_map_missing_record_to_404(client, staff_service, action, method):
    getattr(staff_service, method).side_effect = ValueError("Staff record does not exist")
    assert client.post(staff_url(f"/{STAFF_ID}/{action}")).status_code == 404


# AUTHENTICATION / UNEXPECTED ERRORS

def test_staff_routes_return_401_when_actor_dependency_rejects_request(staff_service):
    app = FastAPI()
    app.include_router(staff_router)
    def reject_request():
        raise HTTPException(status_code=401, detail="Authentication required.")
    app.dependency_overrides[get_authenticated_actor] = reject_request
    app.dependency_overrides[get_staff_service] = lambda: staff_service
    with TestClient(app) as test_client:
        response = test_client.get(staff_url())
    assert response.status_code == 401
    staff_service.list_staff.assert_not_called()
    app.dependency_overrides.clear()


def test_unexpected_value_error_is_not_mapped_to_client_error(staff_service):
    staff_service.list_staff.side_effect = ValueError("Unexpected internal failure")
    app = FastAPI()
    app.include_router(staff_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_staff_service] = lambda: staff_service
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get(staff_url())
    assert response.status_code == 500
    app.dependency_overrides.clear()




# LIST MY DEPARTMENT STAFF

def test_list_my_department_staff_returns_records(client, staff_service):
    staff_service.list_my_department_staff.return_value = [
        make_staff()
    ]

    response = client.get(staff_url("/my-department"))

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["count"] == 1
    assert len(body["staff"]) == 1

    kwargs = staff_service.list_my_department_staff.call_args.kwargs

    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["include_inactive"] is True
    assert isinstance(kwargs["actor_context"], ActorContext)

    # The client must not supply the department ID.
    assert "department_id" not in kwargs

def test_list_my_department_staff_passes_include_inactive_false(
    client, staff_service
):
    staff_service.list_my_department_staff.return_value = []

    response = client.get(
        staff_url("/my-department"),
        params={"include_inactive": "false"},
    )

    assert response.status_code == 200

    kwargs = staff_service.list_my_department_staff.call_args.kwargs

    assert kwargs["include_inactive"] is False

def test_list_my_department_staff_maps_authorization_error_to_403(
    client, staff_service
):
    staff_service.list_my_department_staff.side_effect = AuthorizationError()

    response = client.get(staff_url("/my-department"))

    assert response.status_code == 403