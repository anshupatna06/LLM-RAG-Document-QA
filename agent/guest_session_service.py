from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from secrets import token_urlsafe
from uuid import uuid4, UUID

from agent.guest_session_record import GuestSessionRecord


@dataclass(frozen=True)
class CreatedGuestSession:
    guest_session_id: str
    token: str


# @dataclass(frozen=True)
# class ValidatedGuestSession:
#     guest_session_id: str
#     business_id: str
#     client_id: str
#     room_id: str | None
#     location_id: str | None
from dataclasses import dataclass


@dataclass(frozen=True)
class ValidatedGuestSession:
    guest_session_id: str
    business_id: str
    client_id: str
    room_id: UUID | None
    location_id: UUID | None

    def __post_init__(self):
        """
        Normalize room and location identifiers into UUID objects.

        Guest-session records may store these identifiers as strings,
        but the validated domain representation uses UUIDs.
        """

        for field_name in ("room_id", "location_id"):

            value = getattr(self, field_name)

            if value is None or isinstance(value, UUID):
                continue

            try:
                normalized_value = UUID(str(value))

            except (TypeError, ValueError, AttributeError):
                raise ValueError(
                    f"Invalid UUID value for {field_name}"
                ) from None

            object.__setattr__(
                self,
                field_name,
                normalized_value,
            )

class GuestSessionService:

    def __init__(self, repository):
        self.repository = repository

    def create_guest_session(
        self,
        *,
        business_id: str,
        client_id: str,
        room_id: str | None = None,
        location_id: str | None = None,
    ) -> CreatedGuestSession:

        # Generate a cryptographically secure opaque token.
        raw_token = token_urlsafe(32)

        # Store only the hash, never the raw token.
        token_hash = self._hash_token(raw_token)

        now = datetime.now(timezone.utc)

        session = GuestSessionRecord(
            guest_session_id=str(uuid4()),
            business_id=business_id,
            client_id=client_id,
            token_hash=token_hash,
            room_id=room_id,
            location_id=location_id,
            created_at=now,
            expires_at=now + GuestSessionRecord.ABSOLUTE_LIFETIME,
            last_activity_at=now,
            revoked_at=None,
        )

        self.repository.add(session)

        # Return the raw token only once.
        return CreatedGuestSession(
            guest_session_id=session.guest_session_id,
            token=raw_token,
        )

    def validate_guest_session(
        self,
        token: str,
    ) -> ValidatedGuestSession:

        if not isinstance(token, str):
            raise TypeError("token must be a string.")

        if not token:
            raise ValueError("token cannot be empty.")

        token_hash = self._hash_token(token)

        session = self.repository.get_by_token_hash(token_hash)

        if session is None:
            raise ValueError("Invalid or expired guest session.")

        now = datetime.now(timezone.utc)

        if not session.is_valid_at(now):
            raise ValueError("Invalid or expired guest session.")

        # Refresh last activity after successful validation.
        updated_session = session.model_copy(
            update={"last_activity_at": now}
        )

        self.repository.update(
            updated_session,
            guest_session_id=session.guest_session_id,
        )

        return ValidatedGuestSession(
            guest_session_id=session.guest_session_id,
            business_id=session.business_id,
            client_id=session.client_id,
            room_id=session.room_id,
            location_id=session.location_id,
        )

    def revoke_guest_session(
        self,
        token: str,
    ) -> bool:

        if not isinstance(token, str):
            raise TypeError("token must be a string.")

        if not token:
            raise ValueError("token cannot be empty.")

        token_hash = self._hash_token(token)

        session = self.repository.get_by_token_hash(token_hash)

        # Unknown token: nothing to revoke.
        if session is None:
            return False

        # Repeated revocation is harmless.
        if session.revoked_at is not None:
            return False

        now = datetime.now(timezone.utc)

        revoked_session = session.model_copy(
            update={"revoked_at": now}
        )

        self.repository.update(
            revoked_session,
            guest_session_id=session.guest_session_id,
        )

        return True


    def get_validated_guest_session_by_id(
        self,
        *,
        guest_session_id: str,
        business_id: str,
        client_id: str,
    ) -> ValidatedGuestSession:
        session = self.repository.get_by_id(
            guest_session_id=guest_session_id,
            business_id=business_id,
            client_id=client_id,
        )

        if session is None:
            raise ValueError("Invalid or expired guest session.")

        now = datetime.now(timezone.utc)

        if not session.is_valid_at(now):
            raise ValueError("Invalid or expired guest session.")

        return ValidatedGuestSession(
            guest_session_id=session.guest_session_id,
            business_id=session.business_id,
            client_id=session.client_id,
            room_id=session.room_id,
            location_id=session.location_id,
        )


    @staticmethod
    def _hash_token(token: str) -> str:
        return sha256(token.encode("utf-8")).hexdigest()