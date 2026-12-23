from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError
from agent.locations import LocationRecord, LocationType
from agent.staff import StaffRole
from api.dependencies import get_authenticated_actor
from api.location_routes import location_router, get_location_service


BUSINESS_ID = "business-1"
CLIENT_ID = "client-1"
LOCATION_ID = uuid4()
PARENT_LOCATION_ID = uuid4()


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


def make_location(**overrides) -> LocationRecord:
    now = datetime.now(timezone.utc)
    data = {
        "location_id": LOCATION_ID,
        "business_id": BUSINESS_ID,
        "client_id": CLIENT_ID,
        "name": "Main Building",
        "location_type": LocationType.BUILDING,
        "parent_location_id": None,
        "description": "Primary hotel building",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }
    data.update(overrides)
    return LocationRecord(**data)


@pytest.fixture

def location_service():
    return MagicMock()


@pytest.fixture

def client(location_service):
    app = FastAPI()
    app.include_router(location_router)
    app.dependency_overrides[get_authenticated_actor] = make_actor_context
    app.dependency_overrides[get_location_service] = lambda: location_service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def location_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/locations{path}"


# ---------------------------------------------------------------------------
# CREATE
# ---------------------------------------------------------------------------


def test_create_location_returns_201_and_created_location(client, location_service):
    location = make_location()
    location_service.create_location.return_value = location

    response = client.post(
        location_url(),
        json={
            "name": "Main Building",
            "location_type": "building",
            "description": "Primary hotel building",
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["location"]["location_id"] == str(LOCATION_ID)
    assert body["location"]["name"] == "Main Building"

    kwargs = location_service.create_location.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["name"] == "Main Building"
    assert kwargs["location_type"] == LocationType.BUILDING
    assert kwargs["description"] == "Primary hotel building"
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_create_location_accepts_parent_location_id(client, location_service):
    location_service.create_location.return_value = make_location(
        parent_location_id=PARENT_LOCATION_ID
    )

    response = client.post(
        location_url(),
        json={
            "name": "First Floor",
            "location_type": "floor",
            "parent_location_id": str(PARENT_LOCATION_ID),
        },
    )

    assert response.status_code == 201
    assert location_service.create_location.call_args.kwargs["parent_location_id"] == PARENT_LOCATION_ID


@pytest.mark.parametrize(
    "payload",
    [
        {"location_type": "building"},
        {"name": "Main Building"},
        {"name": "   ", "location_type": "building"},
        {"name": "Main Building", "location_type": "not-a-location-type"},
        {"name": "Main Building", "location_type": "building", "unexpected": True},
        {"name": "Main Building", "location_type": "building", "description": "   "},
        {"name": "Main Building", "location_type": "building", "parent_location_id": "not-a-uuid"},
    ],
)
def test_create_location_rejects_invalid_payload(client, location_service, payload):
    response = client.post(location_url(), json=payload)

    assert response.status_code == 422
    location_service.create_location.assert_not_called()


# ---------------------------------------------------------------------------
# LIST AND GET
# ---------------------------------------------------------------------------


def test_list_locations_returns_count_and_locations(client, location_service):
    locations = [make_location(), make_location(location_id=uuid4(), name="Pool")]
    location_service.list_locations.return_value = locations

    response = client.get(location_url())

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["count"] == 2
    assert len(response.json()["locations"]) == 2
    kwargs = location_service.list_locations.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_list_locations_returns_empty_list(client, location_service):
    location_service.list_locations.return_value = []

    response = client.get(location_url())

    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert response.json()["locations"] == []


def test_get_location_returns_location(client, location_service):
    location_service.get_location.return_value = make_location()

    response = client.get(location_url(f"/{LOCATION_ID}"))

    assert response.status_code == 200
    assert response.json()["location"]["location_id"] == str(LOCATION_ID)
    kwargs = location_service.get_location.call_args.kwargs
    assert kwargs["location_id"] == LOCATION_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_get_location_rejects_invalid_uuid(client, location_service):
    response = client.get(location_url("/not-a-uuid"))

    assert response.status_code == 422
    location_service.get_location.assert_not_called()


# ---------------------------------------------------------------------------
# UPDATE / PATCH SEMANTICS
# ---------------------------------------------------------------------------


def test_update_location_passes_only_supplied_fields(client, location_service):
    location_service.update_location.return_value = make_location(name="Renamed Building")

    response = client.patch(
        location_url(f"/{LOCATION_ID}"),
        json={"name": "Renamed Building"},
    )

    assert response.status_code == 200
    kwargs = location_service.update_location.call_args.kwargs
    assert kwargs["location_id"] == LOCATION_ID
    assert kwargs["name"] == "Renamed Building"
    assert "location_type" not in kwargs
    assert "parent_location_id" not in kwargs
    assert "description" not in kwargs
    assert isinstance(kwargs["actor_context"], ActorContext)


def test_update_location_preserves_explicit_null_for_parent_and_description(client, location_service):
    location_service.update_location.return_value = make_location(
        parent_location_id=None,
        description=None,
    )

    response = client.patch(
        location_url(f"/{LOCATION_ID}"),
        json={"parent_location_id": None, "description": None},
    )

    assert response.status_code == 200
    kwargs = location_service.update_location.call_args.kwargs
    assert "parent_location_id" in kwargs
    assert kwargs["parent_location_id"] is None
    assert "description" in kwargs
    assert kwargs["description"] is None


def test_update_location_rejects_empty_patch(client, location_service):
    response = client.patch(location_url(f"/{LOCATION_ID}"), json={})

    assert response.status_code == 422
    location_service.update_location.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"name": None},
        {"name": "   "},
        {"location_type": None},
        {"location_type": "invalid"},
        {"description": "   "},
        {"parent_location_id": "not-a-uuid"},
        {"unknown_field": "value"},
    ],
)
def test_update_location_rejects_invalid_patch(client, location_service, payload):
    response = client.patch(location_url(f"/{LOCATION_ID}"), json=payload)

    assert response.status_code == 422
    location_service.update_location.assert_not_called()


# ---------------------------------------------------------------------------
# ACTIVATE / DEACTIVATE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "service_method", "is_active"),
    [
        ("deactivate", "deactivate_location", False),
        ("activate", "activate_location", True),
    ],
)
def test_location_lifecycle_endpoints(
    client,
    location_service,
    action,
    service_method,
    is_active,
):
    getattr(location_service, service_method).return_value = make_location(is_active=is_active)

    response = client.post(location_url(f"/{LOCATION_ID}/{action}"))

    assert response.status_code == 200
    assert response.json()["location"]["is_active"] is is_active
    kwargs = getattr(location_service, service_method).call_args.kwargs
    assert kwargs["location_id"] == LOCATION_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert isinstance(kwargs["actor_context"], ActorContext)


# ---------------------------------------------------------------------------
# AUTHORIZATION AND DOMAIN ERROR TRANSLATION
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "service_method", "kwargs"),
    [
        ("post", "", "create_location", {"name": "Main Building", "location_type": "building"}),
        ("get", "", "list_locations", None),
        ("get", f"/{LOCATION_ID}", "get_location", None),
        ("patch", f"/{LOCATION_ID}", "update_location", {"name": "Updated"}),
        ("post", f"/{LOCATION_ID}/deactivate", "deactivate_location", None),
        ("post", f"/{LOCATION_ID}/activate", "activate_location", None),
    ],
)
def test_location_endpoints_return_403_for_authorization_error(
    client, location_service, method, path, service_method, kwargs
):
    getattr(location_service, service_method).side_effect = AuthorizationError()

    response = getattr(client, method)(location_url(path), json=kwargs) if kwargs is not None else getattr(client, method)(location_url(path))

    assert response.status_code == 403
    assert response.json()["detail"] == "You are not authorized to perform this operation."


@pytest.mark.parametrize(
    ("error_message", "expected_status"),
    [
        ("Parent location does not exist within this tenant", 404),
        ("Location does not exist within this tenant", 404),
        ("Location not found.", 404),
        ("Cannot create a child under an inactive location", 409),
        ("Cannot assign an inactive parent location", 409),
        ("Cannot deactivate location while active child locations exist", 409),
        ("Circular location hierarchy detected", 409),
        ("A location cannot be its own parent", 409),
        ("Duplicate location ID", 409),
        ("business_id cannot be empty", 422),
        ("client_id cannot be empty", 422),
        ("Valid business_id and client_id are required.", 422),
    ],
)
def test_known_location_value_errors_are_translated(
    client, location_service, error_message, expected_status
):
    location_service.list_locations.side_effect = ValueError(error_message)

    response = client.get(location_url())

    assert response.status_code == expected_status
    assert response.json()["detail"] == error_message


# def test_unrecognized_value_error_is_not_misreported_as_client_error(client, location_service):
#     client = TestClient(app, raise_server_exceptions=False)
#     response = client.get(
#         "/business-1/client-1/locations"
#     )

#     assert response.status_code == 500


def test_service_is_not_called_when_actor_dependency_fails(location_service):
    app = FastAPI()
    app.include_router(location_router)

    def reject_actor():
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="Authentication required.")

    app.dependency_overrides[get_authenticated_actor] = reject_actor
    app.dependency_overrides[get_location_service] = lambda: location_service

    with TestClient(app) as test_client:
        response = test_client.get(location_url())

    assert response.status_code == 401
    location_service.list_locations.assert_not_called()
