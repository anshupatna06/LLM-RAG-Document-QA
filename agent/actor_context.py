
from typing import Optional
from agent.tenant_membership import TenantMembershipRole

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from agent.activity_logs import ActivityActorType
from agent.staff import StaffRole

class ActorContext(BaseModel):
    """
    Immutable identity context for the actor performing an operation.

    This context is passed between application services and used
    when recording activity logs.

    Authentication is responsible for establishing the identity.
    ActorContext validates the consistency of that identity.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    actor_type: ActivityActorType
    actor_id: str

    # Optional authenticated user identity
    user_id: Optional[str] = None

    # Actor-specific identity references
    staff_id: Optional[str] = None
    platform_admin_id: Optional[str] = None
    guest_session_id: Optional[str] = None

    tenant_membership_id: Optional[str] = None
    tenant_membership_role: Optional[TenantMembershipRole] = None

    business_id: Optional[str] = None
    client_id: Optional[str] = None

    staff_role: Optional[StaffRole] = None

    # --------------------------------------------------
    # Required string validation
    # --------------------------------------------------

    @field_validator("actor_id")
    @classmethod
    def validate_actor_id(cls, value):

        if not isinstance(value, str):
            raise ValueError("actor_id must be a string")

        if not value.strip():
            raise ValueError("actor_id cannot be empty")

        return value.strip()

    # --------------------------------------------------
    # Optional string validation
    # --------------------------------------------------


    @field_validator(
        "user_id",
        "staff_id",
        "platform_admin_id",
        "guest_session_id",
        "business_id",
        "client_id",
        mode="before"
    )
    @classmethod
    def validate_optional_strings(cls, value):
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError(
                "Optional identity fields must be strings"
            )

        value = value.strip()

        if not value:
            raise ValueError(
                "Optional identity fields cannot contain only whitespace"
            )

        return value


    # --------------------------------------------------
    # Actor identity consistency
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_actor_identity(self):

        if self.actor_type == ActivityActorType.STAFF:

            if not self.staff_id:
                raise ValueError(
                    "Staff actors require staff_id"
                )

            if not self.user_id:
                raise ValueError("Staff actors require user_id")

            if self.actor_id != self.staff_id:
                raise ValueError(
                    "actor_id must match staff_id"
                )

            if not self.business_id or not self.client_id:
                raise ValueError(
                    "Staff actors require business_id and client_id"
                )

            if self.staff_role is None:
                raise ValueError(
                    "Staff actors require staff_role"
                )

            if any([
                self.platform_admin_id,
                self.guest_session_id,
                self.tenant_membership_id,
                self.tenant_membership_role,
            ]):
                raise ValueError(
                    "Staff actors cannot contain other "
                    "actor identities"
                )

        elif self.actor_type == ActivityActorType.GUEST:

            if not self.guest_session_id:
                raise ValueError(
                    "Guest actors require guest_session_id"
                )

            if self.actor_id != self.guest_session_id:
                raise ValueError(
                    "actor_id must match guest_session_id"
                )

            if any([
                self.staff_id,
                self.staff_role,
                self.platform_admin_id,
                self.tenant_membership_id,
                self.tenant_membership_role,
            ]):
                raise ValueError(
                    "Guest actors cannot contain other "
                    "actor identities"
                )

        elif self.actor_type == ActivityActorType.PLATFORM_ADMIN:

            if not self.platform_admin_id:
                raise ValueError(
                    "Platform administrators require "
                    "platform_admin_id"
                )

            if self.actor_id != self.platform_admin_id:
                raise ValueError(
                    "actor_id must match platform_admin_id"
                )

            if any([
                self.staff_id,
                self.staff_role,
                self.guest_session_id,
                self.tenant_membership_id,
                self.tenant_membership_role,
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

            if not self.user_id:
                raise ValueError("Tenant members require user_id")

            if self.actor_id != self.tenant_membership_id:
                raise ValueError(
                    "actor_id must match tenant_membership_id"
                )

            if not self.business_id or not self.client_id:
                raise ValueError(
                    "Tenant members require business_id and client_id"
                )

            if self.staff_role is not None:
                raise ValueError(
                    "Tenant members cannot contain staff_role"
                )

            if any([
                self.staff_id,
                self.platform_admin_id,
                self.guest_session_id,
            ]):
                raise ValueError(
                    "Tenant members cannot contain other actor identities"
                )

        elif self.actor_type == ActivityActorType.SYSTEM:

            if any([
                self.staff_id,
                self.staff_role,
                self.platform_admin_id,
                self.guest_session_id,
                self.tenant_membership_id,
                self.tenant_membership_role,
            ]):
                raise ValueError(
                    "System actors cannot contain human actor identities"
                )

        return self
