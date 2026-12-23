
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agent.guest_session_record import GuestSessionRecord


@pytest.fixture
def current_time():
    return datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def valid_guest_session_data(current_time):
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
def guest_session(valid_guest_session_data):
    return GuestSessionRecord(**valid_guest_session_data)




def test_create_valid_room_guest_session(guest_session):
    assert guest_session.guest_session_id == "guest_session_101"
    assert guest_session.business_id == "hotel_101"
    assert guest_session.client_id == "taj"
    assert guest_session.room_id == "room_305"
    assert guest_session.location_id is None


def test_create_valid_location_guest_session(
    valid_guest_session_data,
):
    valid_guest_session_data["room_id"] = None
    valid_guest_session_data["location_id"] = "location_101"

    session = GuestSessionRecord(**valid_guest_session_data)

    assert session.location_id == "location_101"
    assert session.room_id is None


def test_guest_session_is_immutable(guest_session):
    with pytest.raises(ValidationError):
        guest_session.business_id = "another_hotel"


def test_extra_fields_are_rejected(valid_guest_session_data):
    valid_guest_session_data["guest_name"] = "Rahul"

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)





@pytest.mark.parametrize(
    "field",
    ["guest_session_id", "business_id", "client_id"],
)
def test_empty_required_identifier_is_rejected(
    valid_guest_session_data,
    field,
):
    valid_guest_session_data[field] = "   "

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


@pytest.mark.parametrize(
    "token_hash",
    [
        "",
        "invalid",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
    ],
)
def test_invalid_token_hash_is_rejected(
    valid_guest_session_data,
    token_hash,
):
    valid_guest_session_data["token_hash"] = token_hash

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)





def test_both_room_and_location_are_rejected(
    valid_guest_session_data,
):
    valid_guest_session_data["location_id"] = "location_101"

    with pytest.raises(
        ValidationError,
        match="Exactly one",
    ):
        GuestSessionRecord(**valid_guest_session_data)


def test_missing_room_and_location_are_rejected(
    valid_guest_session_data,
):
    valid_guest_session_data["room_id"] = None

    with pytest.raises(
        ValidationError,
        match="Exactly one",
    ):
        GuestSessionRecord(**valid_guest_session_data)


@pytest.mark.parametrize(
    "field",
    ["room_id", "location_id"],
)
def test_empty_target_identifier_is_rejected(
    valid_guest_session_data,
    field,
):
    valid_guest_session_data[field] = "   "

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)




def test_expires_at_must_be_later_than_created_at(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["expires_at"] = current_time

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


def test_absolute_lifetime_must_be_24_hours(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["expires_at"] = (
        current_time + timedelta(hours=12)
    )

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


def test_last_activity_cannot_precede_creation(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["last_activity_at"] = (
        current_time - timedelta(minutes=1)
    )

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


def test_last_activity_cannot_exceed_expiration(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["last_activity_at"] = (
        current_time + timedelta(hours=25)
    )

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


def test_revocation_cannot_precede_creation(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["revoked_at"] = (
        current_time - timedelta(minutes=1)
    )

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)


def test_naive_datetime_is_rejected(valid_guest_session_data):
    valid_guest_session_data["created_at"] = datetime(2026, 12, 10)

    with pytest.raises(ValidationError):
        GuestSessionRecord(**valid_guest_session_data)




def test_session_is_not_expired_before_expiration(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(hours=23)

    assert guest_session.is_expired_at(check_time) is False


def test_session_is_expired_at_exact_expiration(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(hours=24)

    assert guest_session.is_expired_at(check_time) is True


def test_session_is_expired_after_expiration(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(hours=25)

    assert guest_session.is_expired_at(check_time) is True




def test_session_is_not_idle_expired_before_timeout(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(minutes=29)

    assert guest_session.is_idle_expired_at(check_time) is False


def test_session_is_idle_expired_at_exact_timeout(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(minutes=30)

    assert guest_session.is_idle_expired_at(check_time) is True


def test_session_is_idle_expired_after_timeout(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(minutes=35)

    assert guest_session.is_idle_expired_at(check_time) is True




def test_active_session_is_valid(guest_session, current_time):
    assert guest_session.is_valid_at(current_time) is True


def test_revoked_session_is_invalid(
    valid_guest_session_data,
    current_time,
):
    valid_guest_session_data["revoked_at"] = (
        current_time + timedelta(minutes=5)
    )

    session = GuestSessionRecord(**valid_guest_session_data)

    assert session.is_valid_at(
        current_time + timedelta(minutes=10)
    ) is False


def test_expired_session_is_invalid(guest_session, current_time):
    check_time = current_time + timedelta(hours=24)

    assert guest_session.is_valid_at(check_time) is False


def test_idle_expired_session_is_invalid(
    guest_session,
    current_time,
):
    check_time = current_time + timedelta(minutes=30)

    assert guest_session.is_valid_at(check_time) is False




def test_naive_current_time_is_rejected(guest_session):
    naive_time = datetime(2026, 12, 10, 10, 30)

    with pytest.raises(ValueError, match="timezone-aware"):
        guest_session.is_valid_at(naive_time)


def test_non_datetime_current_time_is_rejected(guest_session):
    with pytest.raises(TypeError, match="datetime"):
        guest_session.is_valid_at("2026-12-10")
