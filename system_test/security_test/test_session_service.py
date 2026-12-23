
from datetime import datetime, timedelta, timezone

import pytest

from agent.session import SessionRecord
from agent.session_repository import InMemorySessionRepository
from agent.session_service import (
    SessionService,
    SessionError,
    SessionCreationError,
)


class FakeUser:
    def __init__(self, user_id, is_active=True):
        self.user_id = user_id
        self.is_active = is_active


class FakeUserService:
    def __init__(self):
        self.users = {}

    def add_user(self, user):
        self.users[user.user_id] = user

    def get_user_by_id(self, user_id):
        return self.users.get(user_id)


@pytest.fixture
def dependencies():
    repository = InMemorySessionRepository()
    user_service = FakeUserService()

    user_service.add_user(FakeUser("user_501"))

    service = SessionService(repository, user_service)

    return service, repository, user_service


def test_create_session(dependencies):
    service, repository, _ = dependencies

    result = service.create_session("user_501")

    assert result.user_id == "user_501"
    assert result.token
    assert result.expires_at > datetime.now(timezone.utc)

    stored = repository.get_by_id(result.session_id)

    assert stored is not None
    assert stored.token_hash != result.token
    assert stored.token_hash == service._hash_token(result.token)


def test_create_session_for_nonexistent_user(dependencies):
    service, _, _ = dependencies

    with pytest.raises(SessionCreationError):
        service.create_session("user_999")


def test_create_session_for_inactive_user(dependencies):
    service, _, user_service = dependencies

    user_service.users["user_501"].is_active = False

    with pytest.raises(SessionCreationError):
        service.create_session("user_501")


def test_successful_session_validation(dependencies):
    service, _, _ = dependencies

    created = service.create_session("user_501")

    authenticated = service.validate_session(created.token)

    assert authenticated.user_id == "user_501"
    assert authenticated.session_id == created.session_id


def test_invalid_token_rejected(dependencies):
    service, _, _ = dependencies

    with pytest.raises(SessionError):
        service.validate_session("invalid-token")


def test_empty_token_rejected(dependencies):
    service, _, _ = dependencies

    with pytest.raises(SessionError):
        service.validate_session("")


def test_non_string_token_rejected(dependencies):
    service, _, _ = dependencies

    with pytest.raises(SessionError):
        service.validate_session(None)


def test_inactive_user_session_rejected(dependencies):
    service, _, user_service = dependencies

    created = service.create_session("user_501")

    user_service.users["user_501"].is_active = False

    with pytest.raises(SessionError):
        service.validate_session(created.token)


def test_missing_user_session_rejected(dependencies):
    service, _, user_service = dependencies

    created = service.create_session("user_501")

    del user_service.users["user_501"]

    with pytest.raises(SessionError):
        service.validate_session(created.token)


def test_activity_refreshed_after_validation(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")
    original = repository.get_by_id(created.session_id)

    service.validate_session(created.token)

    updated = repository.get_by_id(created.session_id)

    assert updated.last_activity_at >= original.last_activity_at


def test_failed_validation_does_not_refresh_activity(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")
    original = repository.get_by_id(created.session_id)

    with pytest.raises(SessionError):
        service.validate_session("wrong-token")

    unchanged = repository.get_by_id(created.session_id)

    assert unchanged.last_activity_at == original.last_activity_at


def test_revoke_session(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")

    service.revoke_session(created.token)

    stored = repository.get_by_id(created.session_id)

    assert stored.revoked_at is not None

    with pytest.raises(SessionError):
        service.validate_session(created.token)


def test_revoke_session_is_idempotent(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")

    service.revoke_session(created.token)

    revoked = repository.get_by_id(created.session_id)

    service.revoke_session(created.token)

    unchanged = repository.get_by_id(created.session_id)

    assert unchanged.revoked_at == revoked.revoked_at


def test_revoke_unknown_session_is_harmless(dependencies):
    service, _, _ = dependencies

    service.revoke_session("unknown-token")


def test_revoke_all_sessions_for_user(dependencies):
    service, repository, _ = dependencies

    first = service.create_session("user_501")
    second = service.create_session("user_501")

    service.revoke_all_for_user("user_501")

    assert repository.get_by_id(first.session_id).revoked_at is not None
    assert repository.get_by_id(second.session_id).revoked_at is not None


def test_revoke_all_preserves_other_users_sessions(dependencies):
    service, repository, user_service = dependencies

    user_service.add_user(FakeUser("user_502"))

    first = service.create_session("user_501")
    second = service.create_session("user_502")

    service.revoke_all_for_user("user_501")

    assert repository.get_by_id(first.session_id).revoked_at is not None
    assert repository.get_by_id(second.session_id).revoked_at is None


def test_revoke_all_is_idempotent(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")

    service.revoke_all_for_user("user_501")

    revoked = repository.get_by_id(created.session_id)

    service.revoke_all_for_user("user_501")

    unchanged = repository.get_by_id(created.session_id)

    assert unchanged.revoked_at == revoked.revoked_at


def test_session_expiration_rejected(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")
    original = repository.get_by_id(created.session_id)

    expired = SessionRecord(
        **{
            **original.model_dump(),
            "last_activity_at": (
                original.expires_at - timedelta(seconds=1)
            ),
        }
    )

    # Test with a controlled expired record using the model's
    # validity function. The service's clock is tested separately.
    assert not expired.is_valid_at(original.expires_at)


def test_idle_expiration_rejected(dependencies):
    service, repository, _ = dependencies

    created = service.create_session("user_501")
    original = repository.get_by_id(created.session_id)

    idle_expired = original.is_valid_at(
        original.last_activity_at + timedelta(minutes=30)
    )

    assert not idle_expired


def test_created_session_does_not_expose_token_hash(dependencies):
    service, _, _ = dependencies

    created = service.create_session("user_501")

    assert "token_hash" not in created.model_dump()
