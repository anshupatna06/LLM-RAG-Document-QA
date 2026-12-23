
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class StaffRole(str, Enum):
    FRONT_OFFICE_MANAGER = "front_office_manager"
    RECEPTIONIST = "receptionist"
    HOUSEKEEPING_SUPERVISOR = "housekeeping_supervisor"
    HOUSEKEEPING_ATTENDANT = "housekeeping_attendant"
    DEPARTMENT_STAFF = "department_staff"


class StaffRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # Identity
    staff_id: str
    user_id: str|None = None
    business_id: str
    client_id: str
    full_name: str

    # Organizational placement
    department_id: UUID
    role: StaffRole

    # Contact information
    email: str | None = None
    phone: str | None = None

    # Lifecycle
    is_active: StrictBool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # --------------------------------------------------
    # Required string validation and normalization
    # --------------------------------------------------

    @field_validator(
        "staff_id",
        "business_id",
        "client_id",
        "full_name",
        mode="before",
    )
    @classmethod
    def validate_required_strings(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Value must be a string")

        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty")

        return value


    @field_validator("user_id", mode="before")
    @classmethod
    def validate_user_id(cls, value: Any) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError("user_id must be a string")

        value = value.strip()

        if not value:
            raise ValueError("user_id cannot be empty")

        return value

    # --------------------------------------------------
    # Contact information normalization
    # --------------------------------------------------

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: Any) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError("Email must be a string")

        value = value.strip().lower()

        if not value:
            return None

        return value

    @field_validator("phone", mode="before")
    @classmethod
    def normalize_phone(cls, value: Any) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError("Phone must be a string")

        value = value.strip()

        if not value:
            return None

        return value

    # --------------------------------------------------
    # Timestamp validation
    # --------------------------------------------------

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_aware_timestamps(
        cls,
        value: datetime,
    ) -> datetime:

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamp must be timezone-aware")

        return value

    @model_validator(mode="before")
    @classmethod
    def initialize_timestamps(cls, data: Any) -> Any:

        if not isinstance(data, dict):
            return data

        data = data.copy()

        now = datetime.now(timezone.utc)

        if "created_at" not in data:
            data["created_at"] = now

        if "updated_at" not in data:
            data["updated_at"] = data["created_at"]

        return data

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        return self
