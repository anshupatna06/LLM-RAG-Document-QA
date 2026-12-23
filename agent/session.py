
from datetime import datetime, timedelta
import re
from typing import ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictStr,
    field_validator,
    model_validator,
)


class SessionRecord(BaseModel):
    """
    Represents one authenticated User session.

    Stores only the hash of the session token.
    Session validity depends on revocation, absolute expiration,
    and idle expiration.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # Session policies
    ABSOLUTE_LIFETIME: ClassVar[timedelta] = timedelta(days=7)
    IDLE_TIMEOUT: ClassVar[timedelta] = timedelta(minutes=30)

    # Identity
    session_id: StrictStr
    user_id: StrictStr

    # SHA-256 hash of the opaque session token
    token_hash: StrictStr

    # Lifecycle timestamps
    created_at: datetime
    expires_at: datetime
    last_activity_at: datetime
    revoked_at: datetime | None = None

    @field_validator(
        "session_id",
        "user_id",
        "token_hash",
        mode="before",
    )
    @classmethod
    def normalize_strings(cls, value):
        if not isinstance(value, str):
            raise ValueError("Value must be a string.")

        return value.strip()

    @field_validator("session_id", "user_id")
    @classmethod
    def validate_identifiers(cls, value):
        if not value:
            raise ValueError("Identifier cannot be empty.")

        return value

    @field_validator("token_hash")
    @classmethod
    def validate_token_hash(cls, value):
        if not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError(
                "token_hash must be a valid lowercase SHA-256 hex digest."
            )

        return value

    @field_validator(
        "created_at",
        "expires_at",
        "last_activity_at",
        "revoked_at",
    )
    @classmethod
    def validate_timezone_aware(cls, value):
        if value is None:
            return value

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware.")

        return value

    @model_validator(mode="after")
    def validate_lifecycle(self):
        if self.expires_at <= self.created_at:
            raise ValueError(
                "expires_at must be later than created_at."
            )

        if self.expires_at - self.created_at != self.ABSOLUTE_LIFETIME:
            raise ValueError(
                "Session must have the configured absolute lifetime."
            )

        if self.last_activity_at < self.created_at:
            raise ValueError(
                "last_activity_at cannot precede created_at."
            )

        if self.last_activity_at > self.expires_at:
            raise ValueError(
                "last_activity_at cannot exceed expires_at."
            )

        if (
            self.revoked_at is not None
            and self.revoked_at < self.created_at
        ):
            raise ValueError(
                "revoked_at cannot precede created_at."
            )

        return self

    def is_expired_at(self, current_time: datetime) -> bool:
        self._validate_current_time(current_time)
        return current_time >= self.expires_at

    def is_idle_expired_at(self, current_time: datetime) -> bool:
        self._validate_current_time(current_time)

        return (
            current_time - self.last_activity_at
            >= self.IDLE_TIMEOUT
        )

    def is_valid_at(self, current_time: datetime) -> bool:
        self._validate_current_time(current_time)

        return (
            self.revoked_at is None
            and not self.is_expired_at(current_time)
            and not self.is_idle_expired_at(current_time)
        )

    @staticmethod
    def _validate_current_time(current_time: datetime) -> None:
        if not isinstance(current_time, datetime):
            raise TypeError("current_time must be a datetime.")

        if current_time.tzinfo is None or current_time.utcoffset() is None:
            raise ValueError("current_time must be timezone-aware.")
