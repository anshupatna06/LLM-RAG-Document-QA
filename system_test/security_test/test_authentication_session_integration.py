import pytest

from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService

from agent.session_repository import InMemorySessionRepository
from agent.session_service import SessionService
from uuid import uuid4

from agent.security.password_hasher import PasswordHasher
from agent.security.authentication_service import (
    AuthenticationService,
    AuthenticationResult,
    AuthenticationError,
)
from agent.session_service import SessionError

@pytest.fixture
def authentication_session_setup():
    user_repository = InMemoryUserRepository()
    user_service = UserService(user_repository)

    session_repository = InMemorySessionRepository()

    password_hasher = PasswordHasher()

    session_service = SessionService(
        session_repository=session_repository,
        user_service=user_service,
    )

    authentication_service = AuthenticationService(
        user_service=user_service,
        password_hasher=password_hasher,
        session_service=session_service,
    )

    return {
        "user_service": user_service,
        "session_repository": session_repository,
        "session_service": session_service,
        "password_hasher": password_hasher,
        "authentication_service": authentication_service,
    }



from datetime import datetime, timezone


def create_test_user(user_service, password_hasher, email):
    password_hash = password_hasher.hash_password(
        "secure-password"
    )

    current_time = datetime.now(timezone.utc)

    return user_service.create_user(
        user_id = str(uuid4()),
        email=email,
        password_hash=password_hash,
        created_at=current_time,
        updated_at=current_time,
        is_active=True,
        email_verified=True,
    )


def test_successful_login_creates_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    result = setup["authentication_service"].authenticate(
        "person@example.com",
        "secure-password",
    )

    assert isinstance(result, AuthenticationResult)

    assert result.user_id == user.user_id
    assert result.email == user.email
    assert result.session_id
    assert result.session_token
    assert result.expires_at is not None

    stored_session = setup["session_repository"].get_by_id(
        result.session_id
    )

    assert stored_session is not None
    assert stored_session.user_id == user.user_id

    # Plaintext token is returned; only its hash is persisted.
    assert stored_session.token_hash != result.session_token



def test_invalid_password_does_not_create_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    with pytest.raises(AuthenticationError):
        setup["authentication_service"].authenticate(
            "person@example.com",
            "wrong-password",
        )

    sessions = setup["session_repository"].list_by_user(
        user.user_id
    )

    assert len(sessions) == 0



def test_inactive_user_cannot_create_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    setup["user_service"].deactivate_user(user.user_id)

    with pytest.raises(AuthenticationError):
        setup["authentication_service"].authenticate(
            "person@example.com",
            "secure-password",
        )

    sessions = setup["session_repository"].list_by_user(
        user.user_id
    )

    assert len(sessions) == 0


def test_nonexistent_user_does_not_create_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    with pytest.raises(AuthenticationError):
        setup["authentication_service"].authenticate(
            "unknown@example.com",
            "secure-password",
        )

    # No session should have been created.
    assert len(
        setup["session_repository"]._records
    ) == 0



def test_user_without_password_hash_does_not_create_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    current_time = datetime.now(timezone.utc)

    user = setup["user_service"].create_user(
        user_id=str(uuid4()),
        email="invited@example.com",
        password_hash=None,
        created_at=current_time,
        updated_at=current_time,
        is_active=True,
        email_verified=False,
    )

    with pytest.raises(AuthenticationError):
        setup["authentication_service"].authenticate(
            user.email,
            "secure-password",
        )

    sessions = setup["session_repository"].list_by_user(
        user.user_id
    )

    assert sessions == []



def test_login_with_mixed_case_email_creates_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    result = setup["authentication_service"].authenticate(
        "  PERSON@EXAMPLE.COM  ",
        "secure-password",
    )

    assert result.user_id == user.user_id
    assert result.email == user.email

    assert setup["session_repository"].get_by_id(
        result.session_id
    ) is not None


def test_authenticated_session_token_is_valid(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    result = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    identity = setup["session_service"].validate_session(
        result.session_token
    )

    assert identity.session_id == result.session_id
    assert identity.user_id == user.user_id



def test_multiple_logins_create_independent_sessions(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    first = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    second = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    assert first.session_id != second.session_id
    assert first.session_token != second.session_token

    sessions = setup["session_repository"].list_by_user(
        user.user_id
    )

    assert len(sessions) == 2


def test_logout_one_session_preserves_other_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    first = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    second = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    setup["session_service"].revoke_session(
        first.session_token
    )

    with pytest.raises(SessionError):
        setup["session_service"].validate_session(
            first.session_token
        )

    second_identity = setup["session_service"].validate_session(
        second.session_token
    )

    assert second_identity.user_id == user.user_id



def test_user_deactivation_invalidates_existing_session(
    authentication_session_setup,
):
    setup = authentication_session_setup

    user = create_test_user(
        setup["user_service"],
        setup["password_hasher"],
        "person@example.com",
    )

    result = setup["authentication_service"].authenticate(
        user.email,
        "secure-password",
    )

    setup["user_service"].deactivate_user(user.user_id)

    with pytest.raises(SessionError):
        setup["session_service"].validate_session(
            result.session_token
        )