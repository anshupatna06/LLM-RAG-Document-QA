
from datetime import datetime, timezone, timedelta

import pytest

from agent.user import UserRecord
from agent.user_repository import InMemoryUserRepository


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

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


@pytest.fixture
def repository():
    return InMemoryUserRepository()


# --------------------------------------------------
# 1. Add User
# --------------------------------------------------

def test_add_valid_user(repository):
    user = create_user()

    result = repository.add(user)

    assert result == user
    assert repository.get_by_id("user_001") == user


def test_add_returns_same_user_instance(repository):
    user = create_user()

    result = repository.add(user)

    assert result is user


def test_add_duplicate_user_id_is_rejected(repository):
    user1 = create_user(
        user_id="user_001",
        email="first@example.com",
    )

    user2 = create_user(
        user_id="user_001",
        email="second@example.com",
    )

    repository.add(user1)

    with pytest.raises(ValueError):
        repository.add(user2)


def test_add_duplicate_email_is_rejected(repository):
    user1 = create_user(
        user_id="user_001",
        email="user@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="user@example.com",
    )

    repository.add(user1)

    with pytest.raises(ValueError):
        repository.add(user2)


def test_add_duplicate_email_with_different_case_is_rejected(
    repository,
):
    user1 = create_user(
        user_id="user_001",
        email="user@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="USER@EXAMPLE.COM",
    )

    repository.add(user1)

    with pytest.raises(ValueError):
        repository.add(user2)


def test_add_duplicate_email_with_whitespace_is_rejected(
    repository,
):
    user1 = create_user(
        user_id="user_001",
        email="user@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="  USER@EXAMPLE.COM  ",
    )

    repository.add(user1)

    with pytest.raises(ValueError):
        repository.add(user2)


def test_add_rejects_invalid_input_type(repository):
    with pytest.raises(TypeError):
        repository.add({"user_id": "user_001"})


# --------------------------------------------------
# 2. Get User
# --------------------------------------------------

def test_get_by_id_returns_existing_user(repository):
    user = create_user()

    repository.add(user)

    result = repository.get_by_id("user_001")

    assert result == user


def test_get_by_id_returns_none_for_missing_user(repository):
    result = repository.get_by_id("unknown_user")

    assert result is None


def test_get_by_email_returns_existing_user(repository):
    user = create_user()

    repository.add(user)

    result = repository.get_by_email("user@example.com")

    assert result == user


def test_get_by_email_is_case_insensitive(repository):
    user = create_user()

    repository.add(user)

    result = repository.get_by_email("USER@EXAMPLE.COM")

    assert result == user


def test_get_by_email_handles_whitespace(repository):
    user = create_user()

    repository.add(user)

    result = repository.get_by_email("  USER@EXAMPLE.COM  ")

    assert result == user


def test_get_by_email_returns_none_for_missing_email(repository):
    result = repository.get_by_email("missing@example.com")

    assert result is None


def test_get_by_email_rejects_non_string_input(repository):
    with pytest.raises(TypeError):
        repository.get_by_email(123)


# --------------------------------------------------
# 3. Email Existence Check
# --------------------------------------------------

def test_exists_by_email_returns_true_for_existing_email(
    repository,
):
    user = create_user()

    repository.add(user)

    assert repository.exists_by_email("user@example.com") is True


def test_exists_by_email_returns_false_for_missing_email(
    repository,
):
    assert repository.exists_by_email("missing@example.com") is False


def test_exists_by_email_is_case_insensitive(repository):
    user = create_user()

    repository.add(user)

    assert repository.exists_by_email("USER@EXAMPLE.COM") is True


def test_exists_by_email_can_exclude_current_user(repository):
    user = create_user()

    repository.add(user)

    result = repository.exists_by_email(
        "user@example.com",
        exclude_user_id="user_001",
    )

    assert result is False


def test_exists_by_email_exclusion_does_not_hide_other_users(
    repository,
):
    user1 = create_user(
        user_id="user_001",
        email="user@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="other@example.com",
    )

    repository.add(user1)
    repository.add(user2)

    result = repository.exists_by_email(
        "user@example.com",
        exclude_user_id="user_002",
    )

    assert result is True


def test_exists_by_email_rejects_non_string_input(repository):
    with pytest.raises(TypeError):
        repository.exists_by_email(123)


# --------------------------------------------------
# 4. Update User
# --------------------------------------------------

def test_update_existing_user(repository):
    user = create_user()

    repository.add(user)

    updated_user = UserRecord(
        **{
            **user.model_dump(),
            "email": "updated@example.com",
            "updated_at": datetime.now(timezone.utc)
            + timedelta(seconds=1),
        }
    )

    result = repository.update(user, updated_user)

    assert result == updated_user
    assert repository.get_by_id("user_001") == updated_user
    assert repository.get_by_email("updated@example.com") == updated_user
    assert repository.get_by_email("user@example.com") is None


def test_update_can_keep_existing_email(repository):
    user = create_user()

    repository.add(user)

    updated_user = UserRecord(
        **{
            **user.model_dump(),
            "is_active": False,
            "updated_at": datetime.now(timezone.utc)
            + timedelta(seconds=1),
        }
    )

    result = repository.update(user, updated_user)

    assert result.is_active is False
    assert repository.get_by_email("user@example.com") == updated_user


def test_update_rejects_nonexistent_user(repository):
    user = create_user()

    updated_user = create_user(
        email="updated@example.com",
    )

    with pytest.raises(ValueError):
        repository.update(user, updated_user)


def test_update_rejects_changed_user_id(repository):
    user = create_user()

    repository.add(user)

    updated_user = UserRecord(
        **{
            **user.model_dump(),
            "user_id": "different_user",
        }
    )

    with pytest.raises(ValueError):
        repository.update(user, updated_user)


def test_update_rejects_changed_created_at(repository):
    user = create_user()

    repository.add(user)

    updated_user = UserRecord(
        **{
            **user.model_dump(),
            "created_at": datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
        }
    )

    with pytest.raises(ValueError):
        repository.update(user, updated_user)


def test_update_rejects_another_users_email(repository):
    user1 = create_user(
        user_id="user_001",
        email="first@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="second@example.com",
    )

    repository.add(user1)
    repository.add(user2)

    updated_user = UserRecord(
        **{
            **user1.model_dump(),
            "email": "second@example.com",
        }
    )

    with pytest.raises(ValueError):
        repository.update(user1, updated_user)


def test_failed_update_does_not_modify_existing_user(repository):
    user1 = create_user(
        user_id="user_001",
        email="first@example.com",
    )

    user2 = create_user(
        user_id="user_002",
        email="second@example.com",
    )

    repository.add(user1)
    repository.add(user2)

    updated_user = UserRecord(
        **{
            **user1.model_dump(),
            "email": "second@example.com",
        }
    )

    with pytest.raises(ValueError):
        repository.update(user1, updated_user)

    assert repository.get_by_id("user_001") == user1
    assert repository.get_by_id("user_002") == user2


def test_update_rejects_invalid_user_argument(repository):
    updated_user = create_user()

    with pytest.raises(TypeError):
        repository.update(
            {"user_id": "user_001"},
            updated_user,
        )


def test_update_rejects_invalid_updated_user_argument(repository):
    user = create_user()

    repository.add(user)

    with pytest.raises(TypeError):
        repository.update(
            user,
            {"email": "updated@example.com"},
        )
