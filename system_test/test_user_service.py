
from datetime import datetime, timezone, timedelta

import pytest
from pydantic import ValidationError

from agent.user import UserRecord
from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService


# --------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------

@pytest.fixture
def repository():
    return InMemoryUserRepository()


@pytest.fixture
def service(repository):
    return UserService(repository)


def create_user(
    user_id="user_001",
    email="user@example.com",
    password_hash="hashed_password",
    **overrides,
):
    data = {
        "user_id": user_id,
        "email": email,
        "password_hash": password_hash,
    }

    data.update(overrides)

    return UserRecord(**data)


# --------------------------------------------------
# 1. User Creation
# --------------------------------------------------

def test_create_valid_user(service):
    user = service.create_user(
        user_id="user_001",
        email="USER@EXAMPLE.COM",
        password_hash="hashed_password",
    )

    assert user.user_id == "user_001"
    assert user.email == "user@example.com"
    assert user.password_hash == "hashed_password"


def test_create_user_without_password_hash(service):
    user = service.create_user(
        user_id="user_001",
        email="invited@example.com",
    )

    assert user.password_hash is None


def test_create_user_normalizes_email(service):
    user = service.create_user(
        user_id="user_001",
        email="  USER@EXAMPLE.COM  ",
    )

    assert user.email == "user@example.com"


def test_create_user_rejects_duplicate_email(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    with pytest.raises(ValueError):
        service.create_user(
            user_id="user_002",
            email="USER@EXAMPLE.COM",
        )


def test_create_user_rejects_duplicate_user_id(service):
    service.create_user(
        user_id="user_001",
        email="first@example.com",
    )

    with pytest.raises(ValueError):
        service.create_user(
            user_id="user_001",
            email="second@example.com",
        )


def test_create_user_rejects_invalid_data(service):
    with pytest.raises(ValidationError):
        service.create_user(
            user_id="user_001",
            email="user@example.com",
            is_active="yes",
        )


# --------------------------------------------------
# 2. User Retrieval
# --------------------------------------------------

def test_get_user_by_id_returns_existing_user(service):
    created_user = service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    result = service.get_user_by_id("user_001")

    assert result == created_user


def test_get_user_by_id_returns_none_for_missing_user(service):
    result = service.get_user_by_id("unknown_user")

    assert result is None


def test_get_user_by_email_returns_existing_user(service):
    created_user = service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    result = service.get_user_by_email("user@example.com")

    assert result == created_user


def test_get_user_by_email_is_case_insensitive(service):
    created_user = service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    result = service.get_user_by_email("USER@EXAMPLE.COM")

    assert result == created_user


def test_get_user_by_email_returns_none_for_missing_email(service):
    result = service.get_user_by_email("missing@example.com")

    assert result is None


# --------------------------------------------------
# 3. Update User
# --------------------------------------------------

def test_update_user_email(service):
    service.create_user(
        user_id="user_001",
        email="old@example.com",
    )

    updated_user = service.update_user(
        "user_001",
        email="new@example.com",
    )

    assert updated_user.email == "new@example.com"
    assert updated_user.user_id == "user_001"


def test_update_user_normalizes_new_email(service):
    service.create_user(
        user_id="user_001",
        email="old@example.com",
    )

    updated_user = service.update_user(
        "user_001",
        email="  NEW@EXAMPLE.COM  ",
    )

    assert updated_user.email == "new@example.com"


def test_update_user_can_keep_existing_email(service):
    original_user = service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    updated_user = service.update_user(
        "user_001",
        email="USER@EXAMPLE.COM",
    )

    assert updated_user.email == original_user.email


def test_update_user_rejects_duplicate_email(service):
    service.create_user(
        user_id="user_001",
        email="first@example.com",
    )

    service.create_user(
        user_id="user_002",
        email="second@example.com",
    )

    with pytest.raises(ValueError):
        service.update_user(
            "user_001",
            email="second@example.com",
        )

    # Original record must remain unchanged.
    assert (
        service.get_user_by_id("user_001").email
        == "first@example.com"
    )


def test_update_user_rejects_missing_user(service):
    with pytest.raises(ValueError):
        service.update_user(
            "unknown_user",
            email="new@example.com",
        )


def test_update_user_rejects_no_changes(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    with pytest.raises(ValueError):
        service.update_user("user_001")


def test_update_user_rejects_invalid_email_value(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    with pytest.raises(ValidationError):
        service.update_user(
            "user_001",
            email="   ",
        )


def test_update_user_preserves_user_id_and_created_at(service):
    original_user = service.create_user(
        user_id="user_001",
        email="old@example.com",
    )

    updated_user = service.update_user(
        "user_001",
        email="new@example.com",
    )

    assert updated_user.user_id == original_user.user_id
    assert updated_user.created_at == original_user.created_at


def test_update_user_updates_updated_at(service):
    original_user = service.create_user(
        user_id="user_001",
        email="old@example.com",
    )

    updated_user = service.update_user(
        "user_001",
        email="new@example.com",
    )

    assert updated_user.updated_at >= original_user.updated_at


# --------------------------------------------------
# 4. Password Hash Management
# --------------------------------------------------

def test_set_password_hash(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
        password_hash=None,
    )

    updated_user = service.set_password_hash(
        "user_001",
        "new_hashed_password",
    )

    assert updated_user.password_hash == "new_hashed_password"


def test_set_password_hash_rejects_empty_hash(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
        password_hash=None,
    )

    with pytest.raises(ValidationError):
        service.set_password_hash(
            "user_001",
            "   ",
        )

    assert (
        service.get_user_by_id("user_001").password_hash
        is None
    )


def test_set_password_hash_rejects_non_string_hash(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    with pytest.raises(ValidationError):
        service.set_password_hash(
            "user_001",
            123,
        )


def test_set_password_hash_rejects_missing_user(service):
    with pytest.raises(ValueError):
        service.set_password_hash(
            "unknown_user",
            "hashed_password",
        )


# --------------------------------------------------
# 5. Email Verification
# --------------------------------------------------

def test_verify_email(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    verified_user = service.verify_email("user_001")

    assert verified_user.email_verified is True


def test_verify_email_is_idempotent(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    first_result = service.verify_email("user_001")
    second_result = service.verify_email("user_001")

    assert first_result.email_verified is True
    assert second_result.email_verified is True


def test_verify_email_rejects_missing_user(service):
    with pytest.raises(ValueError):
        service.verify_email("unknown_user")


# --------------------------------------------------
# 6. User Deactivation
# --------------------------------------------------

def test_deactivate_user(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    deactivated_user = service.deactivate_user("user_001")

    assert deactivated_user.is_active is False


def test_deactivate_user_is_idempotent(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    first_result = service.deactivate_user("user_001")
    second_result = service.deactivate_user("user_001")

    assert first_result.is_active is False
    assert second_result.is_active is False


def test_deactivate_user_rejects_missing_user(service):
    with pytest.raises(ValueError):
        service.deactivate_user("unknown_user")


# --------------------------------------------------
# 7. User Activation
# --------------------------------------------------

def test_activate_user(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
        is_active=False,
    )

    activated_user = service.activate_user("user_001")

    assert activated_user.is_active is True


def test_activate_user_is_idempotent(service):
    service.create_user(
        user_id="user_001",
        email="user@example.com",
    )

    first_result = service.activate_user("user_001")
    second_result = service.activate_user("user_001")

    assert first_result.is_active is True
    assert second_result.is_active is True


def test_activate_user_rejects_missing_user(service):
    with pytest.raises(ValueError):
        service.activate_user("unknown_user")


# --------------------------------------------------
# 8. Independent User Lifecycle
# --------------------------------------------------

def test_deactivating_user_preserves_other_user_records(service):
    user1 = service.create_user(
        user_id="user_001",
        email="first@example.com",
    )

    user2 = service.create_user(
        user_id="user_002",
        email="second@example.com",
    )

    service.deactivate_user("user_001")

    assert service.get_user_by_id("user_001").is_active is False
    assert service.get_user_by_id("user_002") == user2
    assert user1.is_active is True


# --------------------------------------------------
# 9. Repository Integration and Record Integrity
# --------------------------------------------------

def test_failed_password_update_does_not_modify_user(service):
    original_user = service.create_user(
        user_id="user_001",
        email="user@example.com",
        password_hash=None,
    )

    with pytest.raises(ValidationError):
        service.set_password_hash(
            "user_001",
            "",
        )

    assert service.get_user_by_id("user_001") == original_user


def test_failed_email_update_does_not_modify_user(service):
    original_user = service.create_user(
        user_id="user_001",
        email="first@example.com",
    )

    service.create_user(
        user_id="user_002",
        email="second@example.com",
    )

    with pytest.raises(ValueError):
        service.update_user(
            "user_001",
            email="second@example.com",
        )

    assert service.get_user_by_id("user_001") == original_user
