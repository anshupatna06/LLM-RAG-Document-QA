
import json

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator
)
from agent.tenant_membership import TenantMembershipRole

# --------------------------------------------------
# Enums
# --------------------------------------------------

class ActivityActorType(str, Enum):
    STAFF = "staff"
    TENANT_MEMBER = "tenant_member"
    GUEST = "guest"
    SYSTEM = "system"
    PLATFORM_ADMIN = "platform_admin"


class ActivityCategory(str, Enum):
    SERVICE_REQUEST = "service_request"
    OPERATIONAL_TASK = "operational_task"
    WORK_ASSIGNMENT = "work_assignment"
    ROOM = "room"
    STAFF = "staff"
    DEPARTMENT = "department"
    TASK_SCHEDULE = "task_schedule"
    SYSTEM = "system"
    LOCATION = "location"




class FrozenDict(dict):

    """A dictionary that prevents modification after construction."""

    def __init__(self, *args, **kwargs):
        source = dict(*args, **kwargs)

        dict.__init__(self)

        for key, value in source.items():
            dict.__setitem__(
                self,
                key,
                freeze_json_value(value)
            )

    def _immutable(self, *args, **kwargs):
        raise TypeError("This dictionary is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


def freeze_json_value(value):

    if isinstance(value, dict):
        return FrozenDict(value)

    if isinstance(value, (list, tuple)):
        return tuple(
            freeze_json_value(item)
            for item in value
        )

    return value




# --------------------------------------------------
# Activity Log Record
# --------------------------------------------------

class ActivityLogRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # 1. Identity
    activity_id: UUID

    # 2. Tenant scope
    business_id: str
    client_id: str

    # 3. Actor snapshot
    actor_type: ActivityActorType
    actor_id: str

    user_id: Optional[str] = None
    staff_id: Optional[str] = None
    platform_admin_id: Optional[str] = None

    tenant_membership_id: Optional[str] = None
    tenant_membership_role: Optional[TenantMembershipRole] = None

    guest_session_id: Optional[str] = None

    # 4. Action information
    action: str
    category: ActivityCategory

    # 5. Affected entity
    entity_type: str
    entity_id: str

    # 6. Activity details
    description: str
    changes: Optional[dict[str, dict[str, Any]]] = None
    reason: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None

    # 7. Correlation
    correlation_id: UUID

    # 8. Timestamps
    occurred_at: datetime
    created_at: datetime


    # --------------------------------------------------
    # Required string validation
    # --------------------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "actor_id",
        "action",
        "entity_type",
        "entity_id",
        "description"
    )
    @classmethod
    def validate_required_strings(cls, value):

        if not value.strip():
            raise ValueError(
                "This field cannot be empty"
            )

        return value.strip()


    # --------------------------------------------------
    # Optional string validation
    # --------------------------------------------------

    @field_validator(
        "user_id",
        "staff_id",
        "platform_admin_id",
        "guest_session_id",
        "reason"
    )
    @classmethod
    def validate_optional_strings(cls, value):

        if value is not None:

            if not value.strip():
                raise ValueError(
                    "Optional string fields cannot contain "
                    "only whitespace"
                )

            return value.strip()

        return value


    # --------------------------------------------------
    # Actor identity consistency
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_actor_identity(self):

        actor_fields = {
            ActivityActorType.STAFF: self.staff_id,
            ActivityActorType.GUEST: self.guest_session_id,
            ActivityActorType.PLATFORM_ADMIN: self.platform_admin_id,
            ActivityActorType.TENANT_MEMBER: self.tenant_membership_id
        }

        expected_actor_id = actor_fields.get(
            self.actor_type
        )

        if expected_actor_id is not None:

            if self.actor_id != expected_actor_id:
                raise ValueError(
                    "actor_id must match the actor-specific identity"
                )

        if self.actor_type == ActivityActorType.STAFF:

            if not self.staff_id:
                raise ValueError(
                    "Staff actors require staff_id"
                )

            if any([
                self.platform_admin_id,
                self.guest_session_id
            ]):
                raise ValueError(
                    "Staff actors cannot contain other actor identities"
                )

        elif self.actor_type == ActivityActorType.GUEST:

            if not self.guest_session_id:
                raise ValueError(
                    "Guest actors require guest_session_id"
                )

            if any([
                self.staff_id,
                self.platform_admin_id
            ]):
                raise ValueError(
                    "Guest actors cannot contain other actor identities"
                )

        elif self.actor_type == ActivityActorType.PLATFORM_ADMIN:

            if not self.platform_admin_id:
                raise ValueError(
                    "Platform administrators require platform_admin_id"
                )

            if any([
                self.staff_id,
                self.guest_session_id
            ]):
                raise ValueError(
                    "Platform administrators cannot contain "
                    "other actor identities"
                )

        elif self.actor_type == ActivityActorType.TENANT_MEMBER:

            if not self.tenant_membership_id:
                raise ValueError(
                    "Tenant members require tenant_membership_id"
                )

            if not self.tenant_membership_role:
                raise ValueError(
                    "Tenant members require tenant_membership_role"
                )

            if any([
                self.staff_id,
                self.guest_session_id,
                self.platform_admin_id
            ]):
                raise ValueError(
                    "Tenant members cannot contain other actor identities"
                )

        elif self.actor_type == ActivityActorType.SYSTEM:

            if any([
                self.staff_id,
                self.platform_admin_id,
                self.guest_session_id,
                self.tenant_membership_id,
                self.tenant_membership_role
            ]):
                raise ValueError(
                    "System actors cannot contain human actor identities"
                )

        return self


    # --------------------------------------------------
    # Changes validation
    # --------------------------------------------------

    @field_validator("changes")
    @classmethod
    def validate_changes(cls, value):

        if value is None:
            return value

        for field_name, change in value.items():

            if not field_name.strip():
                raise ValueError(
                    "Change field names cannot be empty"
                )

            if set(change.keys()) != {"old", "new"}:
                raise ValueError(
                    "Every change must contain exactly "
                    "'old' and 'new' values"
                )

        try:
            json.dumps(
                value,
                allow_nan=False
            )

        except (TypeError, ValueError):
            raise ValueError(
                "Changes must contain JSON-serializable values"
            )

        return freeze_json_value(value)


    # --------------------------------------------------
    # Metadata validation
    # --------------------------------------------------

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value):

        if value is None:
            return value

        try:
            json.dumps(
                value,
                allow_nan=False
            )

        except (TypeError, ValueError):
            raise ValueError(
                "Metadata must contain JSON-serializable values"
            )

        return freeze_json_value(value)


    # --------------------------------------------------
    # Timestamp validation
    # --------------------------------------------------

    @field_validator(
        "occurred_at",
        "created_at"
    )
    @classmethod
    def validate_timestamps(cls, value):

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Timestamps must be timezone-aware"
            )

        return value.astimezone(timezone.utc)


    # --------------------------------------------------
    # Timestamp ordering
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.created_at < self.occurred_at:
            raise ValueError(
                "created_at cannot be earlier than occurred_at"
            )

        return self
