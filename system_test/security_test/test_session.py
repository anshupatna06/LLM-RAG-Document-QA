
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agent.session import SessionRecord


@pytest.fixture
def session_data():
    created_at = datetime(
        2026, 12, 7, 10, 0, tzinfo=timezone.utc
    )

    return {
        "session_id": "session_101",
        "user_id": "user_501",
        "token_hash": "a" * 64,
        "created_at": created_at,
        "expires_at": created_at + timedelta(days=7),
        "last_activity_at": created_at,
        "revoked_at": None,
    }


def test_create_session(session_data):
    session = SessionRecord(**session_data)

    assert session.session_id == "session_101"
    assert session.user_id == "user_501"
    assert session.revoked_at is None


def test_session_is_immutable(session_data):
    session = SessionRecord(**session_data)

    with pytest.raises(ValidationError):
        session.user_id = "user_999"


def test_extra_fields_rejected(session_data):
    session_data["role"] = "receptionist"

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_empty_identifiers_rejected(session_data):
    session_data["user_id"] = "   "

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_invalid_token_hash_rejected(session_data):
    session_data["token_hash"] = "invalid_hash"

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_naive_datetime_rejected(session_data):
    session_data["created_at"] = datetime(2026, 12, 7, 10, 0)

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_expiration_must_be_after_creation(session_data):
    session_data["expires_at"] = session_data["created_at"]

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_absolute_lifetime_must_be_seven_days(session_data):
    session_data["expires_at"] = (
        session_data["created_at"] + timedelta(days=8)
    )

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_last_activity_cannot_precede_creation(session_data):
    session_data["last_activity_at"] = (
        session_data["created_at"] - timedelta(minutes=1)
    )

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_revocation_cannot_precede_creation(session_data):
    session_data["revoked_at"] = (
        session_data["created_at"] - timedelta(minutes=1)
    )

    with pytest.raises(ValidationError):
        SessionRecord(**session_data)


def test_session_valid_within_time_limits(session_data):
    session = SessionRecord(**session_data)

    current_time = session_data["created_at"] + timedelta(minutes=10)

    assert session.is_valid_at(current_time)


def test_session_invalid_after_idle_timeout(session_data):
    session = SessionRecord(**session_data)

    current_time = session_data["created_at"] + timedelta(minutes=30)

    assert session.is_idle_expired_at(current_time)
    assert not session.is_valid_at(current_time)


def test_session_invalid_after_absolute_expiration(session_data):
    session = SessionRecord(**session_data)

    current_time = session_data["expires_at"]

    assert session.is_expired_at(current_time)
    assert not session.is_valid_at(current_time)


def test_revoked_session_is_invalid(session_data):
    session_data["revoked_at"] = (
        session_data["created_at"] + timedelta(minutes=5)
    )

    session = SessionRecord(**session_data)

    current_time = session_data["created_at"] + timedelta(minutes=10)

    assert not session.is_valid_at(current_time)
