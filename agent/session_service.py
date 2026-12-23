
import hashlib
import secrets
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, StrictStr

from agent.session import SessionRecord


class SessionError(Exception):
    """Generic error for invalid or unusable sessions."""

    PUBLIC_MESSAGE = "Invalid or expired session."

    def __init__(self):
        super().__init__(self.PUBLIC_MESSAGE)


class SessionCreationError(Exception):
    """Raised when a session cannot be created."""


class CreatedSession(BaseModel):
    """Safe response returned when a new session is created."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    session_id: StrictStr
    user_id: StrictStr
    token: StrictStr
    expires_at: datetime


class AuthenticatedSession(BaseModel):
    """Safe representation of a validated authenticated session."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    session_id: StrictStr
    user_id: StrictStr


class SessionService:
    """
    Manages the lifecycle of authenticated User sessions.

    Responsibilities:
    - Create sessions.
    - Validate session tokens.
    - Refresh activity.
    - Revoke individual sessions.
    - Revoke all sessions belonging to a User.
    """

    def __init__(
        self,
        session_repository,
        user_service,
    ):
        self._session_repository = session_repository
        self._user_service = user_service

    def create_session(self, user_id: str) -> CreatedSession:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        user = self._user_service.get_user_by_id(user_id.strip())

        if user is None:
            raise SessionCreationError("Cannot create session for this User.")

        if not user.is_active:
            raise SessionCreationError("Cannot create session for this User.")

        current_time = datetime.now(timezone.utc)

        # Generate a high-entropy opaque token.
        token = secrets.token_urlsafe(32)

        # Store only its SHA-256 hash.
        token_hash = self._hash_token(token)

        session = SessionRecord(
            session_id=secrets.token_urlsafe(16),
            user_id=user.user_id,
            token_hash=token_hash,
            created_at=current_time,
            expires_at=(
                current_time + SessionRecord.ABSOLUTE_LIFETIME
            ),
            last_activity_at=current_time,
            revoked_at=None,
        )

        self._session_repository.add(session)

        return CreatedSession(
            session_id=session.session_id,
            user_id=session.user_id,
            token=token,
            expires_at=session.expires_at,
        )

    def validate_session(self, token: str) -> AuthenticatedSession:
        if not isinstance(token, str) or not token:
            raise SessionError()

        token_hash = self._hash_token(token)

        session = self._session_repository.get_by_token_hash(
            token_hash
        )

        if session is None:
            raise SessionError()

        current_time = datetime.now(timezone.utc)

        if not session.is_valid_at(current_time):
            raise SessionError()

        user = self._user_service.get_user_by_id(session.user_id)

        if user is None or not user.is_active:
            raise SessionError()

        # Refresh activity only after all validation succeeds.
        updated_session = SessionRecord(
            **{
                **session.model_dump(),
                "last_activity_at": current_time,
            }
        )

        self._session_repository.update(updated_session)

        return AuthenticatedSession(
            session_id=updated_session.session_id,
            user_id=updated_session.user_id,
        )

    def revoke_session(self, token: str) -> None:
        """
        Revoke one session.

        Repeated logout requests are harmless.
        Unknown tokens are also treated as no-ops.
        """

        if not isinstance(token, str) or not token:
            return

        token_hash = self._hash_token(token)

        session = self._session_repository.get_by_token_hash(
            token_hash
        )

        if session is None or session.revoked_at is not None:
            return

        current_time = datetime.now(timezone.utc)

        revoked_session = SessionRecord(
            **{
                **session.model_dump(),
                "revoked_at": current_time,
            }
        )

        self._session_repository.update(revoked_session)

    def revoke_all_for_user(self, user_id: str) -> None:
        """
        Revoke all existing sessions belonging to one User.

        Historical records are retained.
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        sessions = self._session_repository.list_by_user(
            user_id.strip()
        )

        current_time = datetime.now(timezone.utc)

        for session in sessions:
            if session.revoked_at is not None:
                continue

            revoked_session = SessionRecord(
                **{
                    **session.model_dump(),
                    "revoked_at": current_time,
                }
            )

            self._session_repository.update(revoked_session)

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
