
from datetime import datetime, timezone
from uuid import UUID

import re
from agent.permissions import Permission

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
)
from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.activity_log_service import ActivityLogService
from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.staff_service import StaffService
from agent.authorization_service import AuthorizationService
from agent.staff_repository import InMemoryStaffRepository
# ------------------------------------------
# DEPARTMENT RECORD
# ------------------------------------------

class DepartmentRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # Identity
    department_id: UUID

    # Tenant ownership
    business_id: str
    client_id: str

    # Department information
    name: str
    code: str
    description: str | None = None

    # Department status
    is_active: bool = True

    # Entity timestamps
    created_at: datetime
    updated_at: datetime

    # ------------------------------------------
    # VALIDATION 1: REQUIRED STRINGS
    # ------------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "name"
    )
    @classmethod
    def validate_non_empty_strings(cls, value):

        if not value.strip():
            raise ValueError(
                "This field cannot be empty"
            )

        return value.strip()

    # ------------------------------------------
    # VALIDATION 2: DEPARTMENT CODE
    # ------------------------------------------

    @field_validator("code")
    @classmethod
    def validate_department_code(cls, value):

        if not value.strip():
            raise ValueError(
                "Department code cannot be empty"
            )

        value = value.strip().upper()

        if not re.fullmatch(r"[A-Z0-9_]+", value):
            raise ValueError(
                "Department code can contain only "
                "letters, numbers and underscores"
            )

        return value

    # ------------------------------------------
    # VALIDATION 3: OPTIONAL DESCRIPTION
    # ------------------------------------------

    @field_validator("description")
    @classmethod
    def validate_description(cls, value):

        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError(
                    "Description cannot be empty when provided"
                )

        return value

    # ------------------------------------------
    # VALIDATION 4: UTC TIMESTAMPS
    # ------------------------------------------

    @field_validator(
        "created_at",
        "updated_at"
    )
    @classmethod
    def validate_utc_timestamps(cls, value):

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Timestamps must be timezone-aware"
            )

        return value.astimezone(timezone.utc)

    # ------------------------------------------
    # VALIDATION 5: TIMESTAMP ORDER
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        return self





# ------------------------------------------
# IN-MEMORY DEPARTMENT REPOSITORY
# ------------------------------------------

class InMemoryDepartmentRepository:
    """
    Stores immutable DepartmentRecord domain objects.

    This repository handles storage and retrieval only.
    Business rules belong in DepartmentService.
    """

    def __init__(self, storage=None):
        self.storage = storage if storage is not None else []

    def add(self, department: DepartmentRecord):
        """Store a new department record."""

        if not isinstance(department, DepartmentRecord):
            raise TypeError(
                "Expected a DepartmentRecord instance"
            )

        # Department ID must be globally unique.
        if any(
            item.department_id == department.department_id
            for item in self.storage
        ):
            raise ValueError("Duplicate department ID")

        # Department code must be unique within its tenant.
        if any(
            item.business_id == department.business_id
            and item.client_id == department.client_id
            and item.code == department.code
            for item in self.storage
        ):
            raise ValueError(
                "Department code already exists for this tenant"
            )

        self.storage.append(department)

        return department

    def get_by_id(
        self,
        department_id,
        business_id,
        client_id
    ):
        """Retrieve a department within its tenant."""

        for department in self.storage:
            if (
                department.department_id == department_id
                and department.business_id == business_id
                and department.client_id == client_id
            ):
                return department

        return None

    def get_by_code(
        self,
        code,
        business_id,
        client_id
    ):
        """Retrieve a department using its tenant-scoped code."""

        normalized_code = code.strip().upper()

        for department in self.storage:
            if (
                department.code == normalized_code
                and department.business_id == business_id
                and department.client_id == client_id
            ):
                return department

        return None

    def list_by_tenant(self, business_id, client_id):
        """Retrieve all departments belonging to one tenant."""

        return [
            department
            for department in self.storage
            if (
                department.business_id == business_id
                and department.client_id == client_id
            )
        ]

    def update(self, department, updated_department):
        """Replace an existing department record."""

        if not isinstance(department, DepartmentRecord):
            raise TypeError(
                "Expected a DepartmentRecord instance"
            )

        if not isinstance(updated_department, DepartmentRecord):
            raise TypeError(
                "Expected a DepartmentRecord instance"
            )

        index = next(
            (
                i for i, item in enumerate(self.storage)
                if (
                    item.department_id == department.department_id
                    and item.business_id == department.business_id
                    and item.client_id == department.client_id
                )
            ),
            None
        )

        if index is None:
            raise ValueError(
                "Department does not exist in repository"
            )

        # Preserve department identity and tenant ownership.
        if (
            updated_department.department_id != department.department_id
            or updated_department.business_id != department.business_id
            or updated_department.client_id != department.client_id
        ):
            raise ValueError(
                "Department identity and tenant ownership "
                "cannot be changed"
            )

        # Department code is a stable identifier.
        if updated_department.code != department.code:
            raise ValueError(
                "Department code cannot be changed"
            )

        self.storage[index] = updated_department

        return updated_department






from datetime import datetime, timezone
from uuid import uuid4


_UNSET = object()


class DepartmentService:

    def __init__(self, repository, ActivityLogService, department_authorization_policy):
        self.repository = repository
        self.activity_log_service = ActivityLogService
        self.department_authorization_policy = department_authorization_policy

    # ------------------------------------------
    # TENANT VALIDATION
    # ------------------------------------------

    @staticmethod
    def _validate_tenant_ids(business_id, client_id):

        if not isinstance(business_id, str) or not business_id.strip():
            raise ValueError("business_id cannot be empty")

        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id cannot be empty")

        return business_id.strip(), client_id.strip()

    # ------------------------------------------
    # CREATE DEPARTMENT
    # ------------------------------------------

    def create_department(
        self,
        name,
        code,
        business_id,
        client_id,
        actor_context:ActorContext,
        description=None
    ):

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")


        self.department_authorization_policy.authorize_department_action(
            actor = actor_context,
            permission = Permission.DEPARTMENT_CREATE,
            business_id = business_id,
            client_id = client_id,
            target_department = None
        )

        now = datetime.now(timezone.utc)

        department = DepartmentRecord(
            department_id=uuid4(),
            business_id=business_id,
            client_id=client_id,
            name=name,
            code=code,
            description=description,
            is_active=True,
            created_at=now,
            updated_at=now
        )

        created_department=self.repository.add(department)

        self.activity_log_service.log_activity(
            business_id=business_id,
            client_id=client_id,
            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            action="department_created",
            category=ActivityCategory.DEPARTMENT,
            entity_type="department",
            entity_id=str(created_department.department_id),
            description=f"Department '{created_department.name}' was created.",
            metadata={
                "department_code": created_department.code
            }
        )

        return created_department



    def _get_department_record(
        self,
        department_id,
        business_id,
        client_id
    ):
        department = self.repository.get_by_id(
            department_id,
            business_id,
            client_id
        )

        if department is None:
            raise ValueError("Department not found")

        return department

    # ------------------------------------------
    # GET DEPARTMENT
    # ------------------------------------------



    def get_department(
        self,
        department_id,
        business_id,
        client_id,
        actor_context: ActorContext
    ):
        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        department = self._get_department_record(
            department_id,
            business_id,
            client_id
        )

        self.department_authorization_policy.authorize_department_action(
            actor=actor_context,
            permission=Permission.DEPARTMENT_VIEW,
            business_id=business_id,
            client_id=client_id,
            target_department=department
        )

        return department

    # ------------------------------------------
    # VALIDATE ACTIVE DEPARTMENT
    # ------------------------------------------

    def validate_active_department(
        self,
        department_id,
        business_id,
        client_id
    ):

        department = self._get_department_record(
            department_id,
            business_id,
            client_id
        )

        if not department.is_active:
            raise ValueError(
                "Inactive departments cannot receive new tasks"
            )

        return department

    # ------------------------------------------
    # LIST DEPARTMENTS
    # ------------------------------------------

    def list_departments(self, business_id, client_id, actor_context:ActorContext):

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        allowed_department_id = (
        self.department_authorization_policy.authorize_department_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id
            )
        )

        departments = self.repository.list_by_tenant(
            business_id,
            client_id
        )

        if allowed_department_id is not None:
            departments = [department for department in departments if department.department_id == allowed_department_id]

        return departments

    # ------------------------------------------
    # UPDATE DEPARTMENT
    # ------------------------------------------

    def update_department(
        self,
        department_id,
        business_id,
        client_id,
        actor_context:ActorContext,
        name=_UNSET,
        description=_UNSET
    ):

        business_id, client_id = self._validate_tenant_ids(
        business_id,
        client_id
    )

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")


        department = self._get_department_record(
            department_id,
            business_id,
            client_id
        )

        self.department_authorization_policy.authorize_department_action(
            actor=actor_context,
            permission=Permission.DEPARTMENT_UPDATE,
            business_id=business_id,
            client_id=client_id,
            target_department=department
        )

        if name is _UNSET and description is _UNSET:
            raise ValueError("No department changes were provided")

        updated_data = department.model_dump()

        if name is not _UNSET:
            updated_data["name"] = name

        if description is not _UNSET:
            updated_data["description"] = description

        updated_data["updated_at"] = datetime.now(timezone.utc)

        # Construct a fresh record so Pydantic validation runs again.
        updated_department = DepartmentRecord.model_validate(
            updated_data
        )

        changes = {}

        if department.name != updated_department.name:
            changes["name"] = {
                "old": department.name,
                "new": updated_department.name
            }

        if department.description != updated_department.description:
            changes["description"] = {
                "old": department.description,
                "new": updated_department.description
            }

        saved_department = self.repository.update(
            department,
            updated_department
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
            action="department_updated",
            category=ActivityCategory.DEPARTMENT,
            entity_type="department",
            entity_id=str(saved_department.department_id),
            description=f"Department '{saved_department.name}' was updated.",
            changes=changes
        )

        return saved_department

    # ------------------------------------------
    # DEACTIVATE DEPARTMENT
    # ------------------------------------------

    def deactivate_department(
        self,
        department_id,
        business_id,
        client_id,
        actor_context: ActorContext
    ):

        business_id, client_id = self._validate_tenant_ids(
        business_id,
        client_id
    )

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        department = self._get_department_record(
            department_id,
            business_id,
            client_id
        )


        self.department_authorization_policy.authorize_department_action(
            actor=actor_context,
            permission=Permission.DEPARTMENT_DEACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_department=department
        )

        # Deactivation is idempotent.
        if not department.is_active:
            return department

        updated_department = DepartmentRecord.model_validate({
            **department.model_dump(),
            "is_active": False,
            "updated_at": datetime.now(timezone.utc)
        })

        saved_department = self.repository.update(
            department,
            updated_department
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
            action="department_deactivated",
            category=ActivityCategory.DEPARTMENT,
            entity_type="department",
            entity_id=str(saved_department.department_id),
            description=f"Department '{saved_department.name}' was deactivated."
        )
        return saved_department


    # ------------------------------------------
    # ACTIVATE DEPARTMENT
    # ------------------------------------------

    def activate_department(
        self,
        department_id,
        business_id,
        client_id,
        actor_context: ActorContext
    ):

        business_id, client_id = self._validate_tenant_ids(
        business_id,
        client_id
    )

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        department = self._get_department_record(
            department_id,
            business_id,
            client_id
        )

        self.department_authorization_policy.authorize_department_action(
            actor=actor_context,
            permission=Permission.DEPARTMENT_ACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_department=department
        )

        if department.is_active:
            return department

        updated_department = DepartmentRecord.model_validate({
            **department.model_dump(),
            "is_active": True,
            "updated_at": datetime.now(timezone.utc)
        })

        saved_department = self.repository.update(
        department,
        updated_department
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
            action="department_activated",
            category=ActivityCategory.DEPARTMENT,
            entity_type="department",
            entity_id=str(saved_department.department_id),
            description=f"Department '{saved_department.name}' was activated."
        )

        return saved_department



department_repository = InMemoryDepartmentRepository()
staff_repository = InMemoryStaffRepository()

department_authorization_policy = DepartmentAuthorizationPolicy(
    authorization_service=AuthorizationService,
    staff_repository=staff_repository,
    department_repository=department_repository
)


department_service = DepartmentService(department_repository, ActivityLogService, department_authorization_policy)
