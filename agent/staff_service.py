
from datetime import datetime, timezone
from typing import Any
from uuid import UUID
from agent.staff import StaffRecord, StaffRole
from agent.staff_repository import InMemoryStaffRepository
from agent.actor_context import ActorContext
from agent.activity_logs import ActivityCategory, ActivityCategory, ActivityActorType
from agent.authorization_service import AuthorizationService, AuthorizationError
from agent.staff_authorization_policy import StaffAuthorizationPolicy
from agent.permissions import Permission

_UNSET = object()


class StaffService:

    def __init__(
        self,
        repository: InMemoryStaffRepository,
        department_service,
        activity_log_service,
        user_service,
        staff_authorization_policy: StaffAuthorizationPolicy
    ):
        self.repository = repository
        self.department_service = department_service
        self.activity_log_service=activity_log_service
        self.user_service = user_service
        self.staff_authorization_policy=staff_authorization_policy

    # -----------------------------------------------
    # INTERNAL VALIDATION
    # -----------------------------------------------

    def _validate_department(
        self,
        department_id,
        business_id: str,
        client_id: str
    ):
        """
        Ensure the department exists, is active,
        and belongs to the supplied tenant.
        """
        return self.department_service.validate_active_department(
            department_id,
            business_id,
            client_id
        )



    def _validate_user(
        self,
        user_id: str | None
    ):
        """
        Validate an optional User association.

        A linked User must exist and be active.
        An unlinked Staff record is allowed.
        """
        if user_id is None:
            return

        user = self.user_service.get_user_by_id(user_id)

        if user is None:
            raise ValueError("User does not exist")

        if not user.is_active:
            raise ValueError("Cannot associate an inactive User")

    def _validate_email_uniqueness(
        self,
        email: str | None,
        business_id: str,
        client_id: str,
        exclude_staff_id: str | None = None
    ):
        """
        Email must be unique within a tenant.
        The same email may exist in another tenant.
        """
        if email is None:
            return

        existing = self.repository.get_by_email(
            email,
            business_id,
            client_id
        )

        if existing is not None and existing.staff_id != exclude_staff_id:
            raise ValueError(
                f"Email '{email}' is already registered "
                "within this tenant"
            )

    def _get_existing_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord:
        staff = self.repository.get_by_id(
            staff_id,
            business_id,
            client_id
        )

        if staff is None:
            raise ValueError("Staff record does not exist")

        return staff

    # -----------------------------------------------
    # CREATE STAFF
    # -----------------------------------------------

    def create_staff(self, *, actor_context: ActorContext, **data: Any) -> StaffRecord:
        """
        Validate and create a staff record.
        """
        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        # Construct the record first so that Pydantic
        # validates and normalizes its fields.
        staff = StaffRecord(**data)

        self.staff_authorization_policy.authorize_staff_action(
            actor=actor_context,
            permission=Permission.STAFF_CREATE,
            business_id=staff.business_id,
            client_id=staff.client_id
        )

        self._validate_department(
            staff.department_id,
            staff.business_id,
            staff.client_id
        )

        self._validate_user(staff.user_id)

        self._validate_email_uniqueness(
            staff.email,
            staff.business_id,
            staff.client_id
        )

        created_staff = self.repository.add(staff)

        self.activity_log_service.log_activity(
            business_id=staff.business_id,
            client_id=staff.client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            action="staff_created",
            category=ActivityCategory.STAFF,
            entity_type="staff",
            entity_id=created_staff.staff_id,
            description=f"Staff member '{created_staff.full_name}' was created.",
            metadata={
                "department_id": str(created_staff.department_id),
                "role": created_staff.role.value
            }
        )

        return created_staff

    # -----------------------------------------------
    # GET STAFF
    # -----------------------------------------------

    def get_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord | None:

        return self.repository.get_by_id(
            staff_id,
            business_id,
            client_id
        )


    def get_active_staff_by_user(
        self,
        user_id: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord | None:

        return self.repository.get_active_by_user_and_tenant(
            user_id,
            business_id,
            client_id
        )



    def list_active_staff_by_user(
        self,
        user_id: str,
    ) -> list[StaffRecord]:

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id cannot be empty.")

        user_id = user_id.strip()

        # Ensure the User exists and is active.
        self._validate_user(user_id)

        # Retrieve every Staff record linked to this User.
        staff_records = self.repository.list_by_user(user_id)

        # Exclude inactive Staff records.
        return [
            staff
            for staff in staff_records
            if staff.is_active
        ]

    # -----------------------------------------------
    # LIST STAFF
    # -----------------------------------------------

    
    def list_staff(
        self,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
        include_inactive: bool = True,
    ) -> list[StaffRecord]:

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        # 1. Authorize tenant-wide Staff collection access.
        self.staff_authorization_policy.authorize_staff_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )

        # 2. Retrieve Staff records only after authorization.
        staff_records = self.repository.list_by_tenant(
            business_id,
            client_id,
        )

        # 3. Apply active-status filtering.
        if not include_inactive:
            staff_records = [
                staff
                for staff in staff_records
                if staff.is_active
            ]

        return staff_records

    # -----------------------------------------------
    # LIST DEPARTMENT STAFF
    # -----------------------------------------------

    
    def list_department_staff(
        self,
        department_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
        include_inactive: bool = True,
    ) -> list[StaffRecord]:

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        # 1. Authorize access to the requested department.
        self.staff_authorization_policy.authorize_staff_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
            department_id=department_id,
        )

        # 2. Retrieve department Staff only after authorization.
        staff_records = self.repository.list_by_department(
            department_id,
            business_id,
            client_id,
        )

        # 3. Apply active-status filtering.
        if not include_inactive:
            staff_records = [
                staff
                for staff in staff_records
                if staff.is_active
            ]

        return staff_records



        # -----------------------------------------------
    # LIST AUTHENTICATED SUPERVISOR'S DEPARTMENT STAFF
    # -----------------------------------------------

    def list_my_department_staff(
        self,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
        include_inactive: bool = True,
    ) -> list[StaffRecord]:
        """
        List staff belonging to the authenticated
        Housekeeping Supervisor's own department.

        The department is derived from the current Staff
        record, never supplied by the client.
        """

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        # This endpoint is intended for Staff actors only.
        if actor_context.actor_type != ActivityActorType.STAFF:
            raise AuthorizationError()

        # Resolve the authenticated Staff record.
        staff_id = actor_context.staff_id

        if not staff_id:
            raise AuthorizationError()

        current_staff = self.repository.get_by_id(
            staff_id,
            business_id,
            client_id,
        )

        if current_staff is None:
            raise AuthorizationError()

        # This endpoint is specifically for housekeeping supervisors.
        if current_staff.role != StaffRole.HOUSEKEEPING_SUPERVISOR:
            raise AuthorizationError()

        # Reuse the existing department-level listing method.
        # Its policy check independently validates the actor
        # and verifies that the requested department is their own.
        return self.list_department_staff(
            department_id=current_staff.department_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            include_inactive=include_inactive,
        )

    # -----------------------------------------------
    # UPDATE STAFF
    # -----------------------------------------------

    def update_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
        full_name=_UNSET,
        department_id=_UNSET,
        role=_UNSET,
        email=_UNSET,
        phone=_UNSET
    ) -> StaffRecord:
        """
        Update permitted staff fields.

        Identity, tenant ownership, and created_at
        cannot be modified through this method.
        """
        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        existing = self._get_existing_staff(
            staff_id,
            business_id,
            client_id
        )

        updates = {
            "full_name": full_name,
            "department_id": department_id,
            "role": role,
            "email": email,
            "phone": phone
        }

        changes = {
            key: value
            for key, value in updates.items()
            if value is not _UNSET
        }

        if not changes:
            raise ValueError("At least one field must be provided")


        required_permissions = set()

        if any(field in changes for field in ("full_name", "email", "phone")):
            required_permissions.add(Permission.STAFF_UPDATE)

        if "role" in changes:
            required_permissions.add(Permission.STAFF_CHANGE_ROLE)

        if "department_id" in changes:
            required_permissions.add(Permission.STAFF_ASSIGN_DEPARTMENT)

        for permission in required_permissions:
            self.staff_authorization_policy.authorize_staff_action(
                actor=actor_context,
                permission=permission,
                business_id=business_id,
                client_id=client_id,
                target_staff=existing
            )

        # Validate the new department only when the
        # department is actually being changed.
        if (
            "department_id" in changes
            and changes["department_id"] != existing.department_id
        ):
            self._validate_department(
                changes["department_id"],
                business_id,
                client_id
            )

        # Build a complete new record.
        updated_data = existing.model_dump()

        updated_data.update(changes)

        updated_data["updated_at"] = datetime.now(timezone.utc)

        # Reconstruct instead of using model_copy(update=...).
        # This ensures Pydantic validators run again.
        updated_staff = StaffRecord(**updated_data)

        self._validate_email_uniqueness(
            updated_staff.email,
            business_id,
            client_id,
            exclude_staff_id=staff_id
        )

        audit_changes = {}

        for field in changes:
            old_value = getattr(existing, field)
            new_value = getattr(updated_staff, field)

            if old_value != new_value:
                audit_changes[field] = {
                    "old": old_value.value if hasattr(old_value, "value") else (
                        str(old_value) if isinstance(old_value, UUID) else old_value
                    ),
                    "new": new_value.value if hasattr(new_value, "value") else (
                        str(new_value) if isinstance(new_value, UUID) else new_value
                    )
                }

        # No actual changes: avoid repository write and audit event.
        if not audit_changes:
            return existing

        saved_staff = self.repository.update(
            existing,
            updated_staff
        )

        self.activity_log_service.log_activity(
            business_id=business_id,
            client_id=client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="staff_updated",
            category=ActivityCategory.STAFF,
            entity_type="staff",
            entity_id=saved_staff.staff_id,
            description=f"Staff member '{saved_staff.full_name}' was updated.",
            changes=audit_changes
        )

        return saved_staff

    # -----------------------------------------------
    # DEACTIVATE STAFF
    # -----------------------------------------------

    def deactivate_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str,
        actor_context: ActorContext
    ) -> StaffRecord:

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        existing = self._get_existing_staff(
            staff_id,
            business_id,
            client_id
        )

        self.staff_authorization_policy.authorize_staff_action(
            actor=actor_context,
            permission=Permission.STAFF_DEACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_staff=existing
        )

        if not existing.is_active:
            return existing

        updated_staff = StaffRecord(
            **{
                **existing.model_dump(),
                "is_active": False,
                "updated_at": datetime.now(timezone.utc)
            }
        )

        saved_staff = self.repository.update(
            existing,
            updated_staff
        )

        self.activity_log_service.log_activity(
            business_id=business_id,
            client_id=client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="staff_deactivated",
            category=ActivityCategory.STAFF,
            entity_type="staff",
            entity_id=saved_staff.staff_id,
            description=f"Staff member '{saved_staff.full_name}' was deactivated."
        )

        return saved_staff

    # -----------------------------------------------
    # ACTIVATE STAFF
    # -----------------------------------------------

    def activate_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str,
        actor_context:ActorContext
    ) -> StaffRecord:

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        existing = self._get_existing_staff(
            staff_id,
            business_id,
            client_id
        )

        self.staff_authorization_policy.authorize_staff_action(
            actor=actor_context,
            permission=Permission.STAFF_ACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_staff=existing
        )

        if existing.is_active:
            return existing


        self._validate_user(existing.user_id)

        updated_staff = StaffRecord(
            **{
                **existing.model_dump(),
                "is_active": True,
                "updated_at": datetime.now(timezone.utc)
            }
        )

        saved_staff = self.repository.update(
            existing,
            updated_staff
        )

        self.activity_log_service.log_activity(
            business_id=business_id,
            client_id=client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="staff_activated",
            category=ActivityCategory.STAFF,
            entity_type="staff",
            entity_id=saved_staff.staff_id,
            description=f"Staff member '{saved_staff.full_name}' was activated."
        )

        return saved_staff
