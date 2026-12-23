
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from agent.security.authentication_service import (
    AuthenticationService,
    AuthenticationResult,
)

from agent.security.authentication_service import (
    AuthenticationService,
    AuthenticationError,
    AuthenticatedIdentity,
)
from agent.security.password_hasher import PasswordHasher
from agent.session_service import SessionService
from agent.session_repository import InMemorySessionRepository

@pytest.fixture
def setup_authentication():
    user_service = Mock()
    password_hasher = PasswordHasher()
    session_repository = InMemorySessionRepository()
    session_service = SessionService(
        session_repository = session_repository,
        user_service = user_service,
    )

    authentication_service = AuthenticationService(
        user_service=user_service,
        password_hasher=password_hasher,
        session_service = session_service
    )

    return (
        authentication_service,
        user_service,
        password_hasher,
        session_service,
        session_repository,
    )


def make_user(password_hash, is_active=True):
    return SimpleNamespace(
        user_id="user_101",
        email="person@example.com",
        password_hash=password_hash,
        is_active=is_active,
    )


def test_successful_authentication(setup_authentication):
    auth, user_service, hasher, session_service, session_repository = (
        setup_authentication
    )

    password_hash = hasher.hash_password("secure-password")

    user_service.get_user_by_email.return_value = make_user(
        password_hash
    )

    result = auth.authenticate(
        "person@example.com",
        "secure-password",
    )

    assert isinstance(result, AuthenticationResult)
    assert result.user_id == "user_101"
    assert result.email == "person@example.com"

    assert result.session_id
    assert result.session_token
    assert result.expires_at is not None

    stored_session = session_repository.get_by_id(
        result.session_id
    )

    assert stored_session is not None
    assert stored_session.user_id == "user_101"

    # The stored hash must never equal the plaintext token.
    assert stored_session.token_hash != result.session_token

    assert not hasattr(result, "password_hash")
    assert not hasattr(result, "token_hash")

def test_incorrect_password_fails(setup_authentication):
    auth, user_service, hasher = setup_authentication

    password_hash = hasher.hash_password("secure-password")

    user_service.get_user_by_email.return_value = make_user(
        password_hash
    )

    with pytest.raises(AuthenticationError) as exc:
        auth.authenticate(
            "person@example.com",
            "wrong-password",
        )

    assert str(exc.value) == "Invalid email or password."


def test_nonexistent_user_fails(setup_authentication):
    auth, user_service, _ = setup_authentication

    user_service.get_user_by_email.return_value = None

    with pytest.raises(AuthenticationError):
        auth.authenticate(
            "unknown@example.com",
            "some-password",
        )


def test_inactive_user_cannot_authenticate(setup_authentication):
    auth, user_service, hasher = setup_authentication

    password_hash = hasher.hash_password("secure-password")

    user_service.get_user_by_email.return_value = make_user(
        password_hash,
        is_active=False,
    )

    with pytest.raises(AuthenticationError):
        auth.authenticate(
            "person@example.com",
            "secure-password",
        )


def test_user_without_password_hash_cannot_authenticate(
    setup_authentication,
):
    auth, user_service, _ = setup_authentication

    user_service.get_user_by_email.return_value = make_user(
        password_hash=None
    )

    with pytest.raises(AuthenticationError):
        auth.authenticate(
            "person@example.com",
            "some-password",
        )


def test_email_is_normalized(setup_authentication):
    auth, user_service, hasher = setup_authentication

    password_hash = hasher.hash_password("secure-password")

    user_service.get_user_by_email.return_value = make_user(
        password_hash
    )

    auth.authenticate(
        "  PERSON@EXAMPLE.COM  ",
        "secure-password",
    )

    user_service.get_user_by_email.assert_called_once_with(
        "person@example.com"
    )


def test_empty_email_rejected(setup_authentication):
    auth, user_service, _ = setup_authentication

    with pytest.raises(ValueError):
        auth.authenticate("", "some-password")

    user_service.get_user_by_email.assert_not_called()


def test_non_string_email_rejected(setup_authentication):
    auth, _, _ = setup_authentication

    with pytest.raises(TypeError):
        auth.authenticate(None, "some-password")


def test_non_string_password_rejected(setup_authentication):
    auth, _, _ = setup_authentication

    with pytest.raises(TypeError):
        auth.authenticate("person@example.com", None)


def test_malformed_stored_hash_fails_generically(
    setup_authentication,
):
    auth, user_service, _ = setup_authentication

    user_service.get_user_by_email.return_value = make_user(
        "not-a-valid-hash"
    )

    with pytest.raises(AuthenticationError) as exc:
        auth.authenticate(
            "person@example.com",
            "some-password",
        )

    assert str(exc.value) == "Invalid email or password."


def test_authenticated_identity_is_immutable(
    setup_authentication,
):
    auth, user_service, hasher = setup_authentication

    password_hash = hasher.hash_password("secure-password")

    user_service.get_user_by_email.return_value = make_user(
        password_hash
    )

    identity = auth.authenticate(
        "person@example.com",
        "secure-password",
    )

    with pytest.raises(Exception):
        identity.user_id = "user_202"
