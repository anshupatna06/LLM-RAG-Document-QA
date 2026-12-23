
from datetime import datetime, timezone
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class TenantMembershipRole(str, Enum):
    TENANT_ADMIN = "tenant_admin"
    MANAGER = "manager"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TenantMembership(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    membership_id: str
    user_id: str
    business_id: str
    client_id: str

    role: TenantMembershipRole

    is_active: StrictBool = True

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator(
        "membership_id",
        "user_id",
        "business_id",
        "client_id",
        mode="before",
    )
    @classmethod
    def validate_required_identifiers(cls, value:str) -> str:
        if not isinstance(value, str):
            raise ValueError("Identifier must be a string.")

        value = value.strip()

        if not value:
            raise ValueError("Identifier cannot be empty.")

        return value

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_timezone_aware_datetime(cls, value:datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware.")

        return value

    @model_validator(mode="after")
    def validate_timestamp_order(self):
        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at."
            )

        return self
