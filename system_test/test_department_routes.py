from datetime import datetime, timezone
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError
from agent.departments import DepartmentRecord
from agent.staff import StaffRole
from api.dependencies import get_authenticated_actor
from api.department_routes import department_router, get_department_service


BUSINESS_ID = "business-1"
CLIENT_ID = "client-1"
DEPARTMENT_ID = uuid4()


def make_actor_context() -> ActorContext:
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-1",
        user_id="user-1",
        staff_id="staff-1",
        staff_role=next(iter(StaffRole)),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_department(**overrides) -> DepartmentRecord:
    now = datetime.now(timezone.utc)
    data = {
        "department_id": DEPARTMENT_ID,
        "business_id": BUSINESS_ID,
        "client_id": CLIENT_ID,
        "name": "Housekeeping",
        "code": "HOUSEKEEPING",
        "description": "Room cleaning and maintenance",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return DepartmentRecord(**data)


@pytest.fixture
def department_service():
    return MagicMock()


@pytest.fixture
def client(department_service):
    app = FastAPI()
    app.include_router(department_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_department_service] = lambda: department_service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def department_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/departments{path}"


# CREATE

def test_create_department_returns_201_and_created_department(client, department_service):
    department_service.create_department.return_value = make_department()
    response = client.post(
        department_url(),
        json={
            "name": "Housekeeping",
            "code": "housekeeping",
            "description": "Room cleaning and maintenance",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["department"]["department_id"] == str(DEPARTMENT_ID)
    assert body["department"]["name"] == "Housekeeping"
    assert body["department"]["code"] == "HOUSEKEEPING"

    kwargs = department_service.create_department.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["name"] == "Housekeeping"
    assert kwargs["code"] == "HOUSEKEEPING"
    assert kwargs["description"] == "Room cleaning and maintenance"
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_create_department_normalizes_name_and_code(client, department_service):
    department_service.create_department.return_value = make_department(
        name="Front Office", code="FRONT_OFFICE"
    )
    response = client.post(
        department_url(),
        json={"name": "  Front Office  ", "code": " front_office "},
    )
    assert response.status_code == 201
    kwargs = department_service.create_department.call_args.kwargs
    assert kwargs["name"] == "Front Office"
    assert kwargs["code"] == "FRONT_OFFICE"
    assert kwargs["description"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"code": "HOUSEKEEPING"},
        {"name": "Housekeeping"},
        {"name": "   ", "code": "HOUSEKEEPING"},
        {"name": "Housekeeping", "code": "   "},
        {"name": "Housekeeping", "code": "FRONT OFFICE"},
        {"name": "Housekeeping", "code": "FRONT-OFFICE"},
        {"name": "Housekeeping", "code": "FRONT.OFFICE"},
        {"name": "Housekeeping", "code": "FRONT/OFFICE"},
        {"name": "Housekeeping", "code": "HOUSEKEEPING", "description": "   "},
        {"name": "Housekeeping", "code": "HOUSEKEEPING", "unexpected": True},
    ],
)
def test_create_department_rejects_invalid_payload(client, department_service, payload):
    response = client.post(department_url(), json=payload)
    assert response.status_code == 422
    department_service.create_department.assert_not_called()


# LIST AND GET

def test_list_departments_returns_count_and_departments(client, department_service):
    departments = [
        make_department(),
        make_department(department_id=uuid4(), name="Front Office", code="FRONT_OFFICE"),
    ]
    department_service.list_departments.return_value = departments
    response = client.get(department_url())
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["count"] == 2
    assert len(body["departments"]) == 2
    kwargs = department_service.list_departments.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_list_departments_returns_empty_list(client, department_service):
    department_service.list_departments.return_value = []
    response = client.get(department_url())
    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert response.json()["departments"] == []


def test_get_department_returns_department(client, department_service):
    department_service.get_department.return_value = make_department()
    response = client.get(department_url(f"/{DEPARTMENT_ID}"))
    assert response.status_code == 200
    assert response.json()["department"]["department_id"] == str(DEPARTMENT_ID)
    kwargs = department_service.get_department.call_args.kwargs
    assert kwargs["department_id"] == DEPARTMENT_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_get_department_rejects_invalid_uuid(client, department_service):
    response = client.get(department_url("/not-a-uuid"))
    assert response.status_code == 422
    department_service.get_department.assert_not_called()


# UPDATE / PATCH

def test_update_department_passes_only_supplied_fields(client, department_service):
    department_service.update_department.return_value = make_department(name="Guest Services")
    response = client.patch(
        department_url(f"/{DEPARTMENT_ID}"), json={"name": "Guest Services"}
    )
    assert response.status_code == 200
    kwargs = department_service.update_department.call_args.kwargs
    assert kwargs["department_id"] == DEPARTMENT_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["name"] == "Guest Services"
    assert "description" not in kwargs
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_update_department_can_clear_description_with_explicit_null(client, department_service):
    department_service.update_department.return_value = make_department(description=None)
    response = client.patch(
        department_url(f"/{DEPARTMENT_ID}"), json={"description": None}
    )
    assert response.status_code == 200
    kwargs = department_service.update_department.call_args.kwargs
    assert "description" in kwargs
    assert kwargs["description"] is None
    assert "name" not in kwargs


def test_update_department_accepts_both_mutable_fields(client, department_service):
    department_service.update_department.return_value = make_department(
        name="Guest Services", description=None
    )
    response = client.patch(
        department_url(f"/{DEPARTMENT_ID}"),
        json={"name": "Guest Services", "description": None},
    )
    assert response.status_code == 200
    kwargs = department_service.update_department.call_args.kwargs
    assert kwargs["name"] == "Guest Services"
    assert kwargs["description"] is None


def test_update_department_rejects_empty_patch(client, department_service):
    response = client.patch(department_url(f"/{DEPARTMENT_ID}"), json={})
    assert response.status_code == 422
    department_service.update_department.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"name": None},
        {"name": "   "},
        {"description": "   "},
        {"code": "NEW_CODE"},
        {"is_active": False},
        {"unknown_field": "value"},
    ],
)
def test_update_department_rejects_invalid_patch(client, department_service, payload):
    response = client.patch(department_url(f"/{DEPARTMENT_ID}"), json=payload)
    assert response.status_code == 422
    department_service.update_department.assert_not_called()


def test_update_department_rejects_invalid_uuid(client, department_service):
    response = client.patch(
        department_url("/not-a-uuid"), json={"name": "Guest Services"}
    )
    assert response.status_code == 422
    department_service.update_department.assert_not_called()


# ACTIVATE / DEACTIVATE

@pytest.mark.parametrize(
    ("action", "service_method", "is_active"),
    [
        ("deactivate", "deactivate_department", False),
        ("activate", "activate_department", True),
    ],
)
def test_department_lifecycle_endpoints(
    client, department_service, action, service_method, is_active
):
    getattr(department_service, service_method).return_value = make_department(
        is_active=is_active
    )
    response = client.post(department_url(f"/{DEPARTMENT_ID}/{action}"))
    assert response.status_code == 200
    assert response.json()["department"]["is_active"] is is_active
    kwargs = getattr(department_service, service_method).call_args.kwargs
    assert kwargs["department_id"] == DEPARTMENT_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


# AUTHORIZATION AND DOMAIN ERROR TRANSLATION

@pytest.mark.parametrize(
    ("method", "path", "service_method", "payload"),
    [
        ("post", "", "create_department", {"name": "Housekeeping", "code": "HOUSEKEEPING"}),
        ("get", "", "list_departments", None),
        ("get", f"/{DEPARTMENT_ID}", "get_department", None),
        ("patch", f"/{DEPARTMENT_ID}", "update_department", {"name": "Updated"}),
        ("post", f"/{DEPARTMENT_ID}/deactivate", "deactivate_department", None),
        ("post", f"/{DEPARTMENT_ID}/activate", "activate_department", None),
    ],
)
def test_department_endpoints_return_403_for_authorization_error(
    client, department_service, method, path, service_method, payload
):
    getattr(department_service, service_method).side_effect = AuthorizationError()
    response = getattr(client, method)(
        department_url(path), **({"json": payload} if payload is not None else {})
    )
    assert response.status_code == 403
    assert response.json()["detail"] == (
        "You are not authorized to perform this operation."
    )


@pytest.mark.parametrize(
    ("error_message", "expected_status"),
    [
        ("Department not found", 404),
        ("Department does not exist in repository", 404),
        ("Department code already exists for this tenant", 409),
        ("Duplicate department ID", 409),
        ("Department identity and tenant ownership cannot be changed", 409),
        ("Department code cannot be changed", 409),
        ("No department changes were provided", 422),
        ("business_id cannot be empty", 422),
        ("client_id cannot be empty", 422),
    ],
)
def test_known_department_value_errors_are_translated(
    client, department_service, error_message, expected_status
):
    department_service.list_departments.side_effect = ValueError(error_message)
    response = client.get(department_url())
    assert response.status_code == expected_status
    assert response.json()["detail"] == error_message


def test_unrecognized_value_error_is_not_misreported_as_client_error(department_service):
    app = FastAPI()
    app.include_router(department_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_department_service] = lambda: department_service
    department_service.list_departments.side_effect = ValueError(
        "Unexpected internal failure"
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get(department_url())
    assert response.status_code == 500


def test_service_is_not_called_when_actor_dependency_fails(department_service):
    app = FastAPI()
    app.include_router(department_router)

    def reject_actor():
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="Authentication required.")

    app.dependency_overrides[get_authenticated_actor] = reject_actor
    app.dependency_overrides[get_department_service] = lambda: department_service
    with TestClient(app) as test_client:
        response = test_client.get(department_url())
    assert response.status_code == 401
    department_service.list_departments.assert_not_called()
