
from datetime import datetime, timedelta, timezone

import pytest

from agent.session import SessionRecord
from agent.session_repository import InMemorySessionRepository


@pytest.fixture
def session():
    created_at = datetime(
        2026, 12, 7, 10, 0, tzinfo=timezone.utc
    )

    return SessionRecord(
        session_id="session_101",
        user_id="user_501",
        token_hash="a" * 64,
        created_at=created_at,
        expires_at=created_at + timedelta(days=7),
        last_activity_at=created_at,
    )


@pytest.fixture
def repository():
    return InMemorySessionRepository()


def test_add_session(repository, session):
    result = repository.add(session)

    assert result == session
    assert repository.get_by_id("session_101") == session


def test_reject_duplicate_session_id(repository, session):
    repository.add(session)

    duplicate = SessionRecord(
        **{
            **session.model_dump(),
            "token_hash": "b" * 64,
        }
    )

    with pytest.raises(ValueError):
        repository.add(duplicate)


def test_reject_duplicate_token_hash(repository, session):
    repository.add(session)

    duplicate = SessionRecord(
        **{
            **session.model_dump(),
            "session_id": "session_102",
        }
    )

    with pytest.raises(ValueError):
        repository.add(duplicate)


def test_get_by_token_hash(repository, session):
    repository.add(session)

    result = repository.get_by_token_hash("a" * 64)

    assert result == session


def test_get_nonexistent_session(repository):
    assert repository.get_by_id("missing") is None


def test_get_by_nonexistent_token_hash(repository):
    assert repository.get_by_token_hash("b" * 64) is None


def test_list_sessions_by_user(repository, session):
    repository.add(session)

    result = repository.list_by_user("user_501")

    assert result == [session]


def test_list_sessions_for_user_without_sessions(repository):
    assert repository.list_by_user("user_999") == []


def test_reject_non_session_record(repository):
    with pytest.raises(TypeError):
        repository.add({"session_id": "session_101"})


def test_update_session_activity(repository, session):
    repository.add(session)

    updated = SessionRecord(
        **{
            **session.model_dump(),
            "last_activity_at": (
                session.last_activity_at + timedelta(minutes=10)
            ),
        }
    )

    result = repository.update(updated)

    assert result.last_activity_at == updated.last_activity_at
    assert repository.get_by_id("session_101") == updated
    assert repository.get_by_token_hash("a" * 64) == updated


def test_reject_update_for_nonexistent_session(repository, session):
    with pytest.raises(KeyError):
        repository.update(session)


def test_reject_changing_session_user(repository, session):
    repository.add(session)

    updated = SessionRecord(
        **{
            **session.model_dump(),
            "user_id": "user_999",
        }
    )

    with pytest.raises(ValueError):
        repository.update(updated)


def test_reject_changing_token_hash(repository, session):
    repository.add(session)

    updated = SessionRecord(
        **{
            **session.model_dump(),
            "token_hash": "b" * 64,
        }
    )

    with pytest.raises(ValueError):
        repository.update(updated)


def test_reject_reactivating_revoked_session(repository, session):
    revoked = SessionRecord(
        **{
            **session.model_dump(),
            "revoked_at": (
                session.created_at + timedelta(minutes=10)
            ),
        }
    )

    repository.add(revoked)

    reactivated = SessionRecord(
        **{
            **revoked.model_dump(),
            "revoked_at": None,
        }
    )

    with pytest.raises(ValueError):
        repository.update(reactivated)


def test_reject_moving_activity_backwards(repository, session):
    later_activity = SessionRecord(
        **{
            **session.model_dump(),
            "last_activity_at": (
                session.created_at + timedelta(minutes=20)
            ),
        }
    )

    repository.add(later_activity)

    earlier_activity = SessionRecord(
        **{
            **later_activity.model_dump(),
            "last_activity_at": (
                session.created_at + timedelta(minutes=10)
            ),
        }
    )

    with pytest.raises(ValueError):
        repository.update(earlier_activity)
