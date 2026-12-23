
from datetime import datetime, timezone
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class UserRecord(BaseModel):
    """
    Immutable authentication identity for a human user.

    UserRecord is independent of tenant membership and Staff identity.
    It stores authentication-related information only.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # Identity
    user_id: str
    email: str

    # Authentication
    password_hash: str | None = None

    # Account lifecycle
    is_active: StrictBool = True
    email_verified: StrictBool = False

    # Timestamps
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("user_id", "email", mode="before")
    @classmethod
    def validate_required_strings(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Value must be a string.")

        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty.")

        return value

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.lower()

    @field_validator("password_hash", mode="before")
    @classmethod
    def validate_password_hash(
        cls, value: Any
    ) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError("Password hash must be a string.")

        value = value.strip()

        if not value:
            raise ValueError(
                "Password hash cannot be empty. "
                "Use None when no password has been set."
            )

        return value

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_timezone_aware_timestamps(
        cls, value: datetime
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Timestamp must be timezone-aware."
            )

        return value

    @model_validator(mode="before")
    @classmethod
    def initialize_timestamps(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        data = data.copy()

        now = datetime.now(timezone.utc)

        if data.get("created_at") is None:
            data["created_at"] = now

        if data.get("updated_at") is None:
            data["updated_at"] = data["created_at"]

        return data

    @model_validator(mode="after")
    def validate_timestamp_order(self):
        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at."
            )

        return self
