from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.guest_session_routes import guest_session_router


BUSINESS_ID = "hotel"
CLIENT_ID = "taj"


@pytest.fixture
def services():
    room = SimpleNamespace(room_id="room-uuid-305", room_number="305")
    room_repository = MagicMock()
    room_repository.get_by_number.return_value = room
    room_service = SimpleNamespace(repository=room_repository)

    guest_session_service = MagicMock()
    guest_session_service.create_guest_session.return_value = SimpleNamespace(
        guest_session_id="guest-session-001",
        token="raw-guest-token",
    )
    return room_service, guest_session_service


@pytest.fixture
def client(services):
    room_service, guest_session_service = services
    app = FastAPI()
    app.include_router(guest_session_router)
    app.state.room_service = room_service
    app.state.guest_session_service = guest_session_service
    with TestClient(app) as test_client:
        yield test_client


def test_manual_guest_session_resolves_room_and_creates_session(
    client, services, monkeypatch
):
    monkeypatch.setenv("ALLOW_MANUAL_GUEST_SESSIONS", "true")

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/guest-sessions",
        json={"room_number": " 305 "},
    )

    assert response.status_code == 201
    assert response.json() == {
        "success": True,
        "guest_session_id": "guest-session-001",
        "guest_session_token": "raw-guest-token",
        "room_number": "305",
    }

    room_service, guest_session_service = services
    room_service.repository.get_by_number.assert_called_once_with(
        "305", BUSINESS_ID, CLIENT_ID
    )
    guest_session_service.create_guest_session.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        room_id="room-uuid-305",
    )


def test_manual_guest_session_returns_404_when_room_is_unknown(
    client, services, monkeypatch
):
    monkeypatch.setenv("ALLOW_MANUAL_GUEST_SESSIONS", "true")
    room_service, guest_session_service = services
    room_service.repository.get_by_number.return_value = None

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/guest-sessions",
        json={"room_number": "999"},
    )

    assert response.status_code == 404
    guest_session_service.create_guest_session.assert_not_called()


def test_manual_guest_session_is_disabled_by_default(
    client, monkeypatch
):
    monkeypatch.delenv("ALLOW_MANUAL_GUEST_SESSIONS", raising=False)

    response = client.post(
        f"/{BUSINESS_ID}/{CLIENT_ID}/guest-sessions",
        json={"room_number": "305"},
    )

    assert response.status_code == 404