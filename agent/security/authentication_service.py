
from pydantic import BaseModel, ConfigDict
import secrets

from agent.user_service import UserService
from agent.security.password_hasher import (
    PasswordHasher,
    PasswordHashError,
)
from datetime import datetime
from agent.session_service import SessionService

class AuthenticationError(Exception):
    """Raised when user authentication fails."""


class AuthenticatedIdentity(BaseModel):
    """
    Represents a successfully authenticated User.

    Deliberately excludes sensitive User fields such as password_hash.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    user_id: str
    email: str


class AuthenticationResult(BaseModel):
    """
    Represents a successful authentication with a newly created session.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    user_id: str
    email: str
    session_id: str
    session_token: str
    expires_at: datetime



class AuthenticationService:
    """
    Authenticates Users using email and password.

    This service does not create Users, manage sessions,
    generate tokens, or authorize application operations.
    """

    GENERIC_ERROR_MESSAGE = "Invalid email or password."

    def __init__(
        self,
        user_service: UserService,
        password_hasher: PasswordHasher,
        session_service: SessionService,
    ) -> None:
        self.user_service = user_service
        self.password_hasher = password_hasher
        self.session_service = session_service

        # Used when the User does not exist or has no password hash.
        # This ensures that an Argon2 verification still takes place.
        dummy_password = secrets.token_urlsafe(32)
        self._dummy_password_hash = (
            self.password_hasher.hash_password(dummy_password)
        )

    def authenticate(
        self,
        email: str,
        password: str,
    ) -> AuthenticationResult:
        """
        Authenticate a User using email and password.

        Returns AuthenticationResult on success.
        Raises AuthenticationError on authentication failure.
        """

        if not isinstance(email, str):
            raise TypeError("Email must be a string.")

        if not isinstance(password, str):
            raise TypeError("Password must be a string.")

        normalized_email = email.strip().lower()

        if not normalized_email:
            raise ValueError("Email cannot be empty.")

        user = self.user_service.get_user_by_email(
            normalized_email
        )

        # Unknown User or User without a configured password.
        # Perform dummy verification before returning a generic error.
        if user is None or user.password_hash is None:
            self.password_hasher.verify_password(
                password,
                self._dummy_password_hash,
            )

            raise AuthenticationError(
                self.GENERIC_ERROR_MESSAGE
            )

        # Verify even when the User is inactive.
        # This avoids immediately exposing account status through
        # noticeably different password-verification timing.
        try:
            password_valid = self.password_hasher.verify_password(
                password,
                user.password_hash,
            )

        except PasswordHashError as exc:
            # A corrupted stored hash is an internal security/data issue.
            # Keep the public authentication error generic.
            raise AuthenticationError(
                self.GENERIC_ERROR_MESSAGE
            ) from exc

        if not user.is_active or not password_valid:
            raise AuthenticationError(
                self.GENERIC_ERROR_MESSAGE
            )

        session = self.session_service.create_session(user.user_id)

        return AuthenticationResult(
            user_id=user.user_id,
            email=user.email,
            session_id=session.session_id,
            session_token=session.token,
            expires_at=session.expires_at,
        )
