from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import Mock

from agent.authorization_service import AuthorizationError
from agent.rooms import (
    RoomCreate,
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
)
from api.dependencies import get_authenticated_actor
from api.room_routes import router as room_router
from api.room_routes import get_room_service


BUSINESS_ID = "business-123"
CLIENT_ID = "client-456"

BASE_URL = f"/{BUSINESS_ID}/{CLIENT_ID}/rooms"


@pytest.fixture
def actor_context():
    # The authentication dependency is overridden in these router tests.
    # The service mock lets us verify that this exact object is forwarded.
    return object()


@pytest.fixture
def room_service():
    return Mock()


@pytest.fixture
def client(actor_context, room_service):
    app = FastAPI()
    app.include_router(room_router)

    app.dependency_overrides[get_authenticated_actor] = (
        lambda: actor_context
    )
    app.dependency_overrides[get_room_service] = (
        lambda: room_service
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def room_record():
    now = datetime.now(timezone.utc)

    return RoomRecord(
        room_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        room_number="305",
        room_type_id=None,
        location_id=None,
        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.READY,
        availability_status=RoomAvailabilityStatus.AVAILABLE,
        out_of_order_reason=None,
        out_of_order_since=None,
        availability_updated_at=now,
        availability_updated_by_id="staff-123",
        status_updated_at=now,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def valid_room_payload():
    return {
        "room_number": "305",
        "occupancy_status": "vacant",
        "housekeeping_status": "ready",
        "availability_status": "available",
    }


# --------------------------------------------------
# CREATE ROOM
# --------------------------------------------------

def test_create_room_success(
    client,
    room_service,
    actor_context,
    room_record,
    valid_room_payload,
):
    room_service.create_room.return_value = room_record

    response = client.post(
        BASE_URL,
        json=valid_room_payload,
    )

    assert response.status_code == 201
    assert response.json()["room_id"] == str(room_record.room_id)
    assert response.json()["room_number"] == "305"

    room_service.create_room.assert_called_once()

    call_kwargs = room_service.create_room.call_args.kwargs

    assert isinstance(call_kwargs["data"], RoomCreate)
    assert call_kwargs["data"].room_number == "305"
    assert call_kwargs["business_id"] == BUSINESS_ID
    assert call_kwargs["client_id"] == CLIENT_ID
    assert call_kwargs["actor_context"] is actor_context


def test_create_room_duplicate_room_number_returns_409(
    client,
    room_service,
    valid_room_payload,
):
    room_service.create_room.side_effect = ValueError(
        "Room number already exists for this client"
    )

    response = client.post(
        BASE_URL,
        json=valid_room_payload,
    )

    assert response.status_code == 409


def test_create_room_with_inactive_location_returns_400(
    client,
    room_service,
):
    room_service.create_room.side_effect = ValueError(
        "Cannot assign a room to an inactive location"
    )

    payload = {
        "room_number": "306",
        "location_id": str(uuid4()),
        "occupancy_status": "vacant",
        "housekeeping_status": "ready",
        "availability_status": "available",
    }

    response = client.post(BASE_URL, json=payload)

    assert response.status_code == 400


def test_create_room_invalid_payload_returns_422(
    client,
    room_service,
):
    # Required occupancy/housekeeping/availability fields are missing.
    response = client.post(
        BASE_URL,
        json={"room_number": "305"},
    )

    assert response.status_code == 422
    room_service.create_room.assert_not_called()


def test_create_room_authorization_failure_returns_403(
    client,
    room_service,
    valid_room_payload,
):
    room_service.create_room.side_effect = AuthorizationError()

    response = client.post(
        BASE_URL,
        json=valid_room_payload,
    )

    assert response.status_code == 403


# --------------------------------------------------
# LIST ROOMS
# --------------------------------------------------

def test_list_rooms_success(
    client,
    room_service,
    actor_context,
    room_record,
):
    room_service.list_rooms.return_value = [room_record]

    response = client.get(BASE_URL)

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["room_number"] == "305"

    room_service.list_rooms.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_list_rooms_authorization_failure_returns_403(
    client,
    room_service,
):
    room_service.list_rooms.side_effect = AuthorizationError()

    response = client.get(BASE_URL)

    assert response.status_code == 403


# --------------------------------------------------
# GET ROOM BY NUMBER
# --------------------------------------------------

def test_get_room_by_number_success(
    client,
    room_service,
    actor_context,
    room_record,
):
    room_service.get_room_by_number.return_value = room_record

    response = client.get(f"{BASE_URL}/by-number/305")

    assert response.status_code == 200
    assert response.json()["room_number"] == "305"

    room_service.get_room_by_number.assert_called_once_with(
        room_number="305",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_get_room_by_number_not_found_returns_404(
    client,
    room_service,
):
    room_service.get_room_by_number.return_value = None

    response = client.get(f"{BASE_URL}/by-number/999")

    assert response.status_code == 404


def test_get_room_by_number_authorization_failure_returns_403(
    client,
    room_service,
):
    room_service.get_room_by_number.side_effect = AuthorizationError()

    response = client.get(f"{BASE_URL}/by-number/305")

    assert response.status_code == 403


# --------------------------------------------------
# GET ROOM BY ID
# --------------------------------------------------

def test_get_room_by_id_success(
    client,
    room_service,
    actor_context,
    room_record,
):
    room_service.get_room_by_id.return_value = room_record

    response = client.get(
        f"{BASE_URL}/{room_record.room_id}"
    )

    assert response.status_code == 200
    assert response.json()["room_id"] == str(room_record.room_id)

    room_service.get_room_by_id.assert_called_once_with(
        room_id=room_record.room_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )


def test_get_room_by_id_authorization_failure_returns_403(
    client,
    room_service,
):
    room_service.get_room_by_id.side_effect = AuthorizationError()

    response = client.get(
        f"{BASE_URL}/{uuid4()}"
    )

    assert response.status_code == 403


def test_get_room_by_id_invalid_uuid_returns_422(
    client,
    room_service,
):
    response = client.get(f"{BASE_URL}/not-a-valid-uuid")

    assert response.status_code == 422
    room_service.get_room_by_id.assert_not_called()