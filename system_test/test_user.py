
from datetime import datetime, timezone, timedelta

import pytest
from pydantic import ValidationError

from agent.user import UserRecord


# --------------------------------------------------
# Helper
# --------------------------------------------------

def create_valid_user(**overrides):
    data = {
        "user_id": "user_001",
        "email": "  ANSHU@EXAMPLE.COM  ",
        "password_hash": "hashed_password_value",
    }

    data.update(overrides)

    return UserRecord(**data)


# --------------------------------------------------
# 1. Successful User Creation
# --------------------------------------------------

def test_create_valid_user():
    user = create_valid_user()

    assert user.user_id == "user_001"
    assert user.email == "anshu@example.com"
    assert user.password_hash == "hashed_password_value"


# --------------------------------------------------
# 2. Default Values
# --------------------------------------------------

def test_user_default_values():
    user = UserRecord(
        user_id="user_001",
        email="anshu@example.com",
    )

    assert user.password_hash is None
    assert user.is_active is True
    assert user.email_verified is False


def test_default_timestamps_are_timezone_aware():
    user = create_valid_user()

    assert user.created_at.tzinfo is not None
    assert user.updated_at.tzinfo is not None

    assert user.created_at.utcoffset() is not None
    assert user.updated_at.utcoffset() is not None


def test_updated_at_defaults_to_created_at():
    user = create_valid_user()

    assert user.updated_at == user.created_at


# --------------------------------------------------
# 3. Email Normalization
# --------------------------------------------------

def test_email_is_normalized():
    user = create_valid_user(
        email="  USER@EXAMPLE.COM  "
    )

    assert user.email == "user@example.com"


def test_empty_email_is_rejected():
    with pytest.raises(ValidationError):
        create_valid_user(email="   ")


def test_non_string_email_is_rejected():
    with pytest.raises(ValidationError):
        create_valid_user(email=123)


# --------------------------------------------------
# 4. Password Hash Validation
# --------------------------------------------------

def test_password_hash_can_be_none():
    user = create_valid_user(password_hash=None)

    assert user.password_hash is None


def test_empty_password_hash_is_rejected():
    with pytest.raises(ValidationError):
        create_valid_user(password_hash="   ")


def test_password_hash_is_stripped():
    user = create_valid_user(
        password_hash="  hashed_value  "
    )

    assert user.password_hash == "hashed_value"


def test_non_string_password_hash_is_rejected():
    with pytest.raises(ValidationError):
        create_valid_user(password_hash=123)


# --------------------------------------------------
# 5. Required Field Validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["user_id", "email"],
)
def test_required_fields_cannot_be_empty(field):
    with pytest.raises(ValidationError):
        create_valid_user(**{field: "   "})


@pytest.mark.parametrize(
    "field",
    ["user_id", "email"],
)
def test_required_fields_must_be_strings(field):
    with pytest.raises(ValidationError):
        create_valid_user(**{field: 123})


# --------------------------------------------------
# 6. Strict Boolean Validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["is_active", "email_verified"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [1, 0, "true", "false", None],
)
def test_boolean_fields_reject_non_boolean_values(
    field,
    invalid_value,
):
    with pytest.raises(ValidationError):
        create_valid_user(**{field: invalid_value})


def test_boolean_fields_accept_boolean_values():
    user = create_valid_user(
        is_active=False,
        email_verified=True,
    )

    assert user.is_active is False
    assert user.email_verified is True


# --------------------------------------------------
# 7. Timestamp Validation
# --------------------------------------------------

def test_naive_timestamp_is_rejected():
    naive_datetime = datetime(2026, 1, 1, 10, 0, 0)

    with pytest.raises(ValidationError):
        create_valid_user(created_at=naive_datetime)


def test_aware_timestamp_is_accepted():
    aware_datetime = datetime(
        2026, 1, 1, 10, 0, 0,
        tzinfo=timezone.utc,
    )

    user = create_valid_user(
        created_at=aware_datetime,
        updated_at=aware_datetime,
    )

    assert user.created_at == aware_datetime
    assert user.updated_at == aware_datetime


def test_updated_at_cannot_be_earlier_than_created_at():
    created_at = datetime(
        2026, 1, 2, tzinfo=timezone.utc
    )

    updated_at = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    with pytest.raises(ValidationError):
        create_valid_user(
            created_at=created_at,
            updated_at=updated_at,
        )


# --------------------------------------------------
# 8. Immutability
# --------------------------------------------------

def test_user_record_is_immutable():
    user = create_valid_user()

    with pytest.raises(ValidationError):
        user.email = "new@example.com"


# --------------------------------------------------
# 9. Extra Fields
# --------------------------------------------------

def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        create_valid_user(
            business_id="hotel_001"
        )
