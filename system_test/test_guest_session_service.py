from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

from agent.guest_session_record import GuestSessionRecord
from agent.guest_session_repository import (
    InMemoryGuestSessionRepository,
)
from agent.guest_session_service import (
    GuestSessionService,
    CreatedGuestSession,
    ValidatedGuestSession,
)


@pytest.fixture
def repository():
    return InMemoryGuestSessionRepository()


@pytest.fixture
def service(repository):
    return GuestSessionService(repository)


@pytest.fixture
def current_time():
    return datetime.now(timezone.utc)


def create_stored_session(
    repository,
    current_time,
    *,
    token="test_guest_token",
    created_offset_minutes=0,
    last_activity_offset_minutes=0,
    revoked_at=None,
):
    created_at = current_time - timedelta(
        minutes=created_offset_minutes
    )

    last_activity_at = current_time - timedelta(
        minutes=last_activity_offset_minutes
    )

    record = GuestSessionRecord(
        guest_session_id="guest_session_101",
        business_id="hotel_101",
        client_id="taj",
        token_hash=sha256(token.encode("utf-8")).hexdigest(),
        room_id="room_305",
        location_id=None,
        created_at=created_at,
        expires_at=created_at + timedelta(hours=24),
        last_activity_at=last_activity_at,
        revoked_at=revoked_at,
    )

    repository.add(record)

    return record



def test_create_room_guest_session(service, repository):
    result = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    assert isinstance(result, CreatedGuestSession)
    assert result.guest_session_id
    assert result.token

    stored = repository.get_by_id(
        result.guest_session_id,
        "hotel_101",
        "taj",
    )

    assert stored is not None
    assert stored.room_id == "room_305"
    assert stored.location_id is None


def test_create_location_guest_session(service, repository):
    result = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        location_id="restaurant_101",
    )

    stored = repository.get_by_id(
        result.guest_session_id,
        "hotel_101",
        "taj",
    )

    assert stored is not None
    assert stored.location_id == "restaurant_101"
    assert stored.room_id is None


def test_raw_token_is_not_stored(service, repository):
    result = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    stored = repository.get_by_id(
        result.guest_session_id,
        "hotel_101",
        "taj",
    )

    expected_hash = sha256(
        result.token.encode("utf-8")
    ).hexdigest()

    assert stored.token_hash == expected_hash
    assert stored.token_hash != result.token


def test_each_creation_generates_unique_token(service):
    first = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    second = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    assert first.token != second.token
    assert first.guest_session_id != second.guest_session_id


@pytest.mark.parametrize(
    "target",
    [
        {},
        {"room_id": "room_305", "location_id": "restaurant_101"},
    ],
)
def test_creation_rejects_invalid_target(service, target):
    with pytest.raises(ValueError):
        service.create_guest_session(
            business_id="hotel_101",
            client_id="taj",
            **target,
        )





def test_validate_guest_session(service, repository):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    result = service.validate_guest_session(created.token)

    assert isinstance(result, ValidatedGuestSession)
    assert result.guest_session_id == created.guest_session_id
    assert result.business_id == "hotel_101"
    assert result.client_id == "taj"
    assert result.room_id == "room_305"
    assert result.location_id is None


def test_validate_location_guest_session(service):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        location_id="restaurant_101",
    )

    result = service.validate_guest_session(created.token)

    assert result.location_id == "restaurant_101"
    assert result.room_id is None


def test_validation_updates_last_activity(
    service,
    repository,
    current_time,
):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    stored_before = repository.get_by_id(
        created.guest_session_id,
        "hotel_101",
        "taj",
    )

    result = service.validate_guest_session(created.token)

    stored_after = repository.get_by_id(
        created.guest_session_id,
        "hotel_101",
        "taj",
    )

    assert stored_after.last_activity_at >= stored_before.last_activity_at



def test_validate_unknown_token_raises_error(service):
    with pytest.raises(ValueError, match="Invalid or expired"):
        service.validate_guest_session("unknown_token")


@pytest.mark.parametrize(
    "token, expected_message",
    [
        ("", "token cannot be empty."),
        (" ", "Invalid or expired"),
    ],
)
def test_validate_empty_or_whitespace_token(
    service,
    token,
    expected_message,
):
    with pytest.raises(ValueError, match=expected_message):
        service.validate_guest_session(token)

def test_validate_non_string_token_raises_type_error(service):
    with pytest.raises(TypeError, match="token must be a string"):
        service.validate_guest_session(123)



def test_validate_expired_session(
    service,
    repository,
    current_time,
):
    record = create_stored_session(
        repository,
        current_time,
        created_offset_minutes=25 * 60,
        last_activity_offset_minutes=25 * 60,
    )

    token = "test_guest_token"

    with pytest.raises(ValueError, match="Invalid or expired"):
        service.validate_guest_session(token)


def test_validate_idle_expired_session(
    service,
    repository,
    current_time,
):
    create_stored_session(
        repository,
        current_time,
        created_offset_minutes=40,
        last_activity_offset_minutes=31,
    )

    with pytest.raises(ValueError, match="Invalid or expired"):
        service.validate_guest_session("test_guest_token")





def test_revoke_guest_session(
    service,
    repository,
):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    result = service.revoke_guest_session(created.token)

    assert result is True

    stored = repository.get_by_id(
        created.guest_session_id,
        "hotel_101",
        "taj",
    )

    assert stored.revoked_at is not None


def test_revoked_session_cannot_be_validated(
    service,
):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    service.revoke_guest_session(created.token)

    with pytest.raises(ValueError, match="Invalid or expired"):
        service.validate_guest_session(created.token)


def test_revoke_unknown_token_returns_false(service):
    result = service.revoke_guest_session("unknown_token")

    assert result is False


def test_repeated_revocation_returns_false(service):
    created = service.create_guest_session(
        business_id="hotel_101",
        client_id="taj",
        room_id="room_305",
    )

    first_result = service.revoke_guest_session(created.token)
    second_result = service.revoke_guest_session(created.token)

    assert first_result is True
    assert second_result is False


def test_revoke_non_string_token_raises_type_error(service):
    with pytest.raises(TypeError, match="token must be a string"):
        service.revoke_guest_session(123)



import pytest
from unittest.mock import MagicMock

from agent.guest_session_service import (
    GuestSessionService,
    ValidatedGuestSession,
)


@pytest.fixture
def guest_session_dependencies():
    repository = MagicMock()
    service = GuestSessionService(repository)

    return service, repository




def test_get_validated_guest_session_by_id_success(
    guest_session_dependencies,
):
    service, repository = guest_session_dependencies

    session = MagicMock()
    session.guest_session_id = "guest_123"
    session.business_id = "business_123"
    session.client_id = "client_123"
    session.room_id = "room_123"
    session.location_id = None
    session.is_valid_at.return_value = True

    repository.get_by_id.return_value = session

    result = service.get_validated_guest_session_by_id(
        guest_session_id="guest_123",
        business_id="business_123",
        client_id="client_123",
    )

    assert isinstance(result, ValidatedGuestSession)

    assert result.guest_session_id == "guest_123"
    assert result.business_id == "business_123"
    assert result.client_id == "client_123"
    assert result.room_id == "room_123"
    assert result.location_id is None

    repository.get_by_id.assert_called_once_with(
        guest_session_id="guest_123",
        business_id="business_123",
        client_id="client_123",
    )

    session.is_valid_at.assert_called_once()




def test_get_validated_guest_session_by_id_not_found(
    guest_session_dependencies,
):
    service, repository = guest_session_dependencies

    repository.get_by_id.return_value = None

    with pytest.raises(
        ValueError,
        match="Invalid or expired guest session",
    ):
        service.get_validated_guest_session_by_id(
            guest_session_id="unknown_guest",
            business_id="business_123",
            client_id="client_123",
        )



def test_get_validated_guest_session_by_id_invalid_session(
    guest_session_dependencies,
):
    service, repository = guest_session_dependencies

    session = MagicMock()
    session.is_valid_at.return_value = False

    repository.get_by_id.return_value = session

    with pytest.raises(
        ValueError,
        match="Invalid or expired guest session",
    ):
        service.get_validated_guest_session_by_id(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
        )