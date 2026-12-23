from datetime import datetime, timedelta, timezone

import pytest

from agent.guest_session_record import GuestSessionRecord
from agent.guest_session_repository import (
    InMemoryGuestSessionRepository,
)


@pytest.fixture
def current_time():
    return datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def valid_session_data(current_time):
    return {
        "guest_session_id": "guest_session_101",
        "business_id": "hotel_101",
        "client_id": "taj",
        "token_hash": "a" * 64,
        "room_id": "room_305",
        "location_id": None,
        "created_at": current_time,
        "expires_at": current_time + timedelta(hours=24),
        "last_activity_at": current_time,
        "revoked_at": None,
    }


@pytest.fixture
def guest_session(valid_session_data):
    return GuestSessionRecord(**valid_session_data)


@pytest.fixture
def repository():
    return InMemoryGuestSessionRepository()



def test_add_guest_session(repository, guest_session):
    result = repository.add(guest_session)

    assert result == guest_session


def test_get_by_id_returns_existing_session(
    repository,
    guest_session,
):
    repository.add(guest_session)

    result = repository.get_by_id(
        guest_session.guest_session_id,
        guest_session.business_id,
        guest_session.client_id,
    )

    assert result == guest_session


def test_get_by_id_returns_none_for_missing_session(repository):
    result = repository.get_by_id(
        "unknown_session",
        "hotel_101",
        "taj",
    )

    assert result is None


def test_get_by_id_rejects_wrong_tenant(
    repository,
    guest_session,
):
    repository.add(guest_session)

    result = repository.get_by_id(
        guest_session.guest_session_id,
        "another_hotel",
        "taj",
    )

    assert result is None


def test_get_by_id_rejects_wrong_client(
    repository,
    guest_session,
):
    repository.add(guest_session)

    result = repository.get_by_id(
        guest_session.guest_session_id,
        "hotel_101",
        "another_client",
    )

    assert result is None


def test_get_by_token_hash_returns_existing_session(
    repository,
    guest_session,
):
    repository.add(guest_session)

    result = repository.get_by_token_hash(
        guest_session.token_hash
    )

    assert result == guest_session


def test_get_by_token_hash_returns_none_for_unknown_hash(
    repository,
):
    result = repository.get_by_token_hash("b" * 64)

    assert result is None



def test_add_rejects_wrong_record_type(repository):
    with pytest.raises(TypeError):
        repository.add({"guest_session_id": "guest_session_101"})


def test_add_rejects_duplicate_guest_session_id(
    repository,
    guest_session,
):
    repository.add(guest_session)

    duplicate = guest_session.model_copy(
        update={"token_hash": "b" * 64}
    )

    with pytest.raises(ValueError, match="already exists"):
        repository.add(duplicate)


def test_add_rejects_duplicate_token_hash(
    repository,
    guest_session,
):
    repository.add(guest_session)

    duplicate = GuestSessionRecord(
        **{
            **guest_session.model_dump(),
            "guest_session_id": "guest_session_102",
        }
    )

    with pytest.raises(ValueError, match="Token hash"):
        repository.add(duplicate)


@pytest.mark.parametrize(
    "session_id,business_id,client_id",
    [
        (123, "hotel_101", "taj"),
        ("guest_session_101", 123, "taj"),
        ("guest_session_101", "hotel_101", 123),
    ],
)
def test_get_by_id_rejects_non_string_arguments(
    repository,
    session_id,
    business_id,
    client_id,
):
    with pytest.raises(TypeError):
        repository.get_by_id(
            session_id,
            business_id,
            client_id,
        )


def test_get_by_token_hash_rejects_non_string_argument(repository):
    with pytest.raises(TypeError):
        repository.get_by_token_hash(123)


def test_update_guest_session(repository, guest_session, current_time):
    repository.add(guest_session)

    updated = guest_session.model_copy(
        update={
            "last_activity_at": current_time + timedelta(minutes=5)
        }
    )

    result = repository.update(updated, guest_session_id=guest_session.guest_session_id,)

    assert result == updated

    stored = repository.get_by_id(
        updated.guest_session_id,
        updated.business_id,
        updated.client_id,
    )

    assert stored.last_activity_at == (
        current_time + timedelta(minutes=5)
    )


def test_update_rejects_wrong_record_type(repository):
    with pytest.raises(TypeError):
        repository.update({"guest_session_id": "guest_session_101"})


def test_update_rejects_nonexistent_session(
    repository,
    guest_session,
):
    with pytest.raises(KeyError, match="does not exist"):
        repository.update(guest_session, guest_session_id=guest_session.guest_session_id,)


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("guest_session_id", "guest_session_999"),
        ("business_id", "another_hotel"),
        ("client_id", "another_client"),
        ("token_hash", "b" * 64),
        ("room_id", "room_410"),
        ("location_id", "location_101"),
        (
            "created_at",
            datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc),
        ),
        (
            "expires_at",
            datetime(2026, 12, 11, 11, 0, tzinfo=timezone.utc),
        ),
    ],
)
def test_update_rejects_immutable_field_changes(
    repository,
    guest_session,
    field,
    new_value,
):
    repository.add(guest_session)

    updated = guest_session.model_copy(
        update={field: new_value}
    )

    with pytest.raises(ValueError, match="cannot be changed"):
        repository.update(updated, guest_session_id=guest_session.guest_session_id,)


def test_update_rejects_activity_timestamp_moving_backwards(
    repository,
    guest_session,
    current_time,
):
    repository.add(guest_session)

    later_session = guest_session.model_copy(
        update={
            "last_activity_at": current_time + timedelta(minutes=10)
        }
    )

    repository.update(later_session, guest_session_id=guest_session.guest_session_id,)

    earlier_session = later_session.model_copy(
        update={
            "last_activity_at": current_time + timedelta(minutes=5)
        }
    )

    with pytest.raises(ValueError, match="cannot move backwards"):
        repository.update(earlier_session, guest_session_id=guest_session.guest_session_id,)



def test_update_allows_revoking_active_session(
    repository,
    guest_session,
    current_time,
):
    repository.add(guest_session)

    revoked = guest_session.model_copy(
        update={
            "revoked_at": current_time + timedelta(minutes=10)
        }
    )

    result = repository.update(revoked, guest_session_id=guest_session.guest_session_id,)

    assert result.revoked_at == current_time + timedelta(minutes=10)


def test_revoked_session_cannot_be_reactivated(
    repository,
    guest_session,
    current_time,
):
    repository.add(guest_session)

    revoked = guest_session.model_copy(
        update={
            "revoked_at": current_time + timedelta(minutes=10)
        }
    )

    repository.update(revoked, guest_session_id=guest_session.guest_session_id,)

    reactivated = revoked.model_copy(
        update={"revoked_at": None}
    )

    with pytest.raises(ValueError, match="revocation"):
        repository.update(reactivated, guest_session_id=guest_session.guest_session_id,)


def test_revocation_timestamp_cannot_be_changed(
    repository,
    guest_session,
    current_time,
):
    repository.add(guest_session)

    revoked = guest_session.model_copy(
        update={
            "revoked_at": current_time + timedelta(minutes=10)
        }
    )

    repository.update(revoked, guest_session_id=guest_session.guest_session_id,)

    changed_revocation = revoked.model_copy(
        update={
            "revoked_at": current_time + timedelta(minutes=20)
        }
    )

    with pytest.raises(ValueError, match="revocation"):
        repository.update(changed_revocation, guest_session_id=guest_session.guest_session_id,)