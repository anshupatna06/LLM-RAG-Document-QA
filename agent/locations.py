
from datetime import datetime, timezone
from uuid import UUID, uuid4
from enum import Enum
from agent.activity_log_service import ActivityLogService
from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
)

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.location_authorization_policy import LocationAuthorizationPolicy
from agent.permissions import Permission

_UNSET = object()
# ------------------------------------------
# LOCATION TYPE
# ------------------------------------------

class LocationType(str, Enum):

    BUILDING = "building"
    FLOOR = "floor"
    WING = "wing"
    PUBLIC_AREA = "public_area"
    DEPARTMENT_AREA = "department_area"
    FACILITY = "facility"
    OTHER = "other"


# ------------------------------------------
# LOCATION RECORD
# ------------------------------------------

class LocationRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # Identity
    location_id: UUID

    # Tenant ownership
    business_id: str
    client_id: str

    # Location information
    name: str
    location_type: LocationType
    parent_location_id: UUID | None = None
    description: str | None = None

    # Location status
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
    # VALIDATION 2: OPTIONAL DESCRIPTION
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
    # VALIDATION 3: UTC TIMESTAMPS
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
    # VALIDATION 4: RECORD-LEVEL RULES
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_location_relationships(self):

        # A location cannot be its own parent.
        if self.parent_location_id == self.location_id:
            raise ValueError(
                "A location cannot be its own parent"
            )

        # Timestamp ordering.
        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        return self





# ------------------------------------------
# IN-MEMORY LOCATION REPOSITORY
# ------------------------------------------

class InMemoryLocationRepository:
    """
    Stores immutable LocationRecord domain objects.

    This repository handles storage and retrieval only.
    Business rules belong in LocationService.
    """

    def __init__(self, storage=None):
        self.storage = storage if storage is not None else []

    def add(self, location: LocationRecord):
        """Store a new location record."""

        if not isinstance(location, LocationRecord):
            raise TypeError(
                "Expected a LocationRecord instance"
            )

        # Location ID must be globally unique.
        if any(
            item.location_id == location.location_id
            for item in self.storage
        ):
            raise ValueError("Duplicate location ID")

        self.storage.append(location)

        return location

    def get_by_id(
        self,
        location_id,
        business_id,
        client_id
    ):
        """Retrieve a location within its tenant."""

        for location in self.storage:
            if (
                location.location_id == location_id
                and location.business_id == business_id
                and location.client_id == client_id
            ):
                return location

        return None

    def list_by_tenant(self, business_id, client_id):
        """Retrieve all locations belonging to one tenant."""

        return [
            location
            for location in self.storage
            if (
                location.business_id == business_id
                and location.client_id == client_id
            )
        ]

    def update(self, location, updated_location):
        """Replace an existing location record."""

        if not isinstance(location, LocationRecord):
            raise TypeError(
                "Expected a LocationRecord instance"
            )

        if not isinstance(updated_location, LocationRecord):
            raise TypeError(
                "Expected a LocationRecord instance"
            )

        index = next(
            (
                i for i, item in enumerate(self.storage)
                if (
                    item.location_id == location.location_id
                    and item.business_id == location.business_id
                    and item.client_id == location.client_id
                )
            ),
            None
        )

        if index is None:
            raise ValueError(
                "Location does not exist in repository"
            )

        # Preserve location identity and tenant ownership.
        if (
            updated_location.location_id != location.location_id
            or updated_location.business_id != location.business_id
            or updated_location.client_id != location.client_id
        ):
            raise ValueError(
                "Location identity and tenant ownership "
                "cannot be changed"
            )

        self.storage[index] = updated_location

        return updated_location


location_repository = InMemoryLocationRepository()



# ------------------------------------------
# LOCATION SERVICE
# ------------------------------------------

class LocationService:
    """
    Handles Location domain business logic.

    The service validates relationships and coordinates
    operations between LocationRecord and its repository.
    """

    def __init__(self, repository: InMemoryLocationRepository, activity_log_service: ActivityLogService, authorization_policy: LocationAuthorizationPolicy,):

        self.repository = repository
        self.activity_log_service=activity_log_service
        self.authorization_policy = authorization_policy



    # ------------------------------------------
    # VALIDATE TENANT IDENTIFIERS
    # ------------------------------------------

    def _validate_tenant_ids(
        self,
        business_id: str,
        client_id: str
    ):
        """Validate and normalize tenant identifiers."""

        if not isinstance(business_id, str):
            raise ValueError(
                "business_id must be a string"
            )

        if not isinstance(client_id, str):
            raise ValueError(
                "client_id must be a string"
            )

        business_id = business_id.strip()
        client_id = client_id.strip()

        if not business_id:
            raise ValueError(
                "business_id cannot be empty"
            )

        if not client_id:
            raise ValueError(
                "client_id cannot be empty"
            )

        return business_id, client_id


    # ------------------------------------------
    # CREATE LOCATION
    # ------------------------------------------

    def create_location(
        self,
        business_id: str,
        client_id: str,
        name: str,
        location_type: LocationType,
        parent_location_id: UUID | None = None,
        description: str | None = None,
        *,
        actor_context: ActorContext
    ):
        if not isinstance(actor_context, ActorContext):
           raise ValueError("A valid ActorContext is required")

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        self.authorization_policy.authorize_location_action(
            actor=actor_context,
            permission=Permission.LOCATION_CREATE,
            business_id=business_id,
            client_id=client_id,
        )

        # STEP 1: Validate parent location if provided.

        if parent_location_id is not None:

            parent_location = self.repository.get_by_id(
                parent_location_id,
                business_id,
                client_id
            )

            if parent_location is None:
                raise ValueError(
                    "Parent location does not exist "
                    "within this tenant"
                )

            if not parent_location.is_active:
                raise ValueError(
                    "Cannot create a child under an inactive location"
                )

        # STEP 2: Generate identity and timestamps.

        now = datetime.now(timezone.utc)

        # STEP 3: Construct a validated domain record.

        location = LocationRecord(
            location_id=uuid4(),
            business_id=business_id,
            client_id=client_id,
            name=name,
            location_type=location_type,
            parent_location_id=parent_location_id,
            description=description,
            is_active=True,
            created_at=now,
            updated_at=now
        )

        # STEP 4: Persist through the repository.

        saved_location = self.repository.add(location)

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
            action="location_created",
            category=ActivityCategory.LOCATION,
            entity_type="location",
            entity_id=str(saved_location.location_id),
            description=f"Location '{saved_location.name}' was created.",
            changes={
                "name": {
                    "old": None,
                    "new": saved_location.name
                },
                "location_type": {
                    "old": None,
                    "new": saved_location.location_type.value
                },
                "parent_location_id": {
                    "old": None,
                    "new": (
                        str(saved_location.parent_location_id)
                        if saved_location.parent_location_id
                        else None
                    )
                },
                "description": {
                    "old": None,
                    "new": saved_location.description
                }
            }
        )

        return saved_location



    # ------------------------------------------
    # VALIDATE PARENT HIERARCHY
    # ------------------------------------------

    def validate_parent_hierarchy(
        self,
        location_id: UUID,
        parent_location_id: UUID,
        business_id: str,
        client_id: str
    ):
        """
        Validate that assigning a new parent does not
        create a circular location hierarchy.
        """

        current_parent_id = parent_location_id

        visited_ids = set()

        while current_parent_id is not None:

            # The proposed parent chain has reached
            # the location being updated.
            if current_parent_id == location_id:
                raise ValueError(
                    "Circular location hierarchy detected"
                )

            # Defensive protection against an already
            # corrupted hierarchy.
            if current_parent_id in visited_ids:
                raise ValueError(
                    "Existing circular hierarchy detected"
                )

            visited_ids.add(current_parent_id)

            parent = self.repository.get_by_id(
                current_parent_id,
                business_id,
                client_id
            )

            if parent is None:
                raise ValueError(
                    "Parent location does not exist "
                    "within this tenant"
                )

            if not parent.is_active:
                raise ValueError(
                    "Cannot assign an inactive parent location"
                )

            current_parent_id = parent.parent_location_id



    # ------------------------------------------
    # UPDATE LOCATION
    # ------------------------------------------

    def update_location(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
        name: str | None = None,
        location_type: LocationType | None = None,
        parent_location_id=_UNSET,
        description=_UNSET,
        *,
        actor_context: ActorContext
    ):
        """Update location information and hierarchy."""

        if not isinstance(actor_context, ActorContext):
            raise ValueError("A valid ActorContext is required")

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )


        self.authorization_policy.authorize_location_action(
            actor=actor_context,
            permission=Permission.LOCATION_UPDATE,
            business_id=business_id,
            client_id=client_id,
            target_location_id=location_id,
        )

        # STEP 1: Retrieve the existing location.

        location = self._get_location_record(
            location_id,
            business_id,
            client_id
        )

        if location is None:
            raise ValueError(
                "Location does not exist within this tenant"
            )

        # STEP 2: Determine the resulting parent.

        new_parent_id = (
            location.parent_location_id
            if parent_location_id is _UNSET
            else parent_location_id
        )

        # STEP 3: Validate the new parent if necessary.

        if new_parent_id is not None:

            if new_parent_id == location_id:
                raise ValueError(
                    "A location cannot be its own parent"
                )

            if new_parent_id != location.parent_location_id:
                self.validate_parent_hierarchy(
                    location_id,
                    new_parent_id,
                    business_id,
                    client_id
                )

        # STEP 4: Construct a fresh validated record.

        updated_data = location.model_dump()

        if name is not None:
            updated_data["name"] = name

        if location_type is not None:
            updated_data["location_type"] = location_type

        updated_data["parent_location_id"] = new_parent_id

        if description is not _UNSET:
            updated_data["description"] = description

        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_location = LocationRecord(**updated_data)

        # STEP 5: Persist the updated record.

        # STEP 5: Persist the updated record.

        saved_location = self.repository.update(
            location,
            updated_location
        )

        # STEP 6: Prepare audit changes using actual differences.

        audit_changes = {}

        if location.name != saved_location.name:
            audit_changes["name"] = {
                "old": location.name,
                "new": saved_location.name
            }

        if location.location_type != saved_location.location_type:
            audit_changes["location_type"] = {
                "old": location.location_type.value,
                "new": saved_location.location_type.value
            }

        if location.parent_location_id != saved_location.parent_location_id:
            audit_changes["parent_location_id"] = {
                "old": (
                    str(location.parent_location_id)
                    if location.parent_location_id is not None
                    else None
                ),
                "new": (
                    str(saved_location.parent_location_id)
                    if saved_location.parent_location_id is not None
                    else None
                )
            }

        if location.description != saved_location.description:
            audit_changes["description"] = {
                "old": location.description,
                "new": saved_location.description
            }

        # STEP 7: Record the activity.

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
            action="location_updated",
            category=ActivityCategory.LOCATION,
            entity_type="location",
            entity_id=str(saved_location.location_id),
            description=f"Location '{saved_location.name}' was updated.",
            changes=audit_changes or None
        )

        return saved_location




    # ------------------------------------------
    # GET LOCATION
    # ------------------------------------------

    def get_location(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext
    ):
        """Retrieve a location within its tenant."""

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        # print("\n===== LOCATION REPOSITORY DEBUG =====")

        # print(
        #     "LocationService repository ID:",
        #     id(self.repository)
        # )

        # print(
        #     "AuthorizationPolicy repository ID:",
        #     id(self.authorization_policy.location_repository)
        # )

        # print(
        #     "Same repository:",
        #     self.repository is self.authorization_policy.location_repository
        # )

        # print(
        #     "LocationService repository records:",
        #     self.repository.list_by_tenant(business_id, client_id)
        # )

        # print("=====================================\n")

        self.authorization_policy.authorize_location_action(
            actor=actor_context,
            permission=Permission.LOCATION_VIEW,
            business_id=business_id,
            client_id=client_id,
            target_location_id=location_id,
        )

        location = self._get_location_record(
            location_id,
            business_id,
            client_id
        )

        if location is None:
            raise ValueError(
                "Location does not exist within this tenant"
            )

        return location




    def get_location_for_service_request(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
    ):
        """
        Internal tenant-scoped Location lookup for ServiceRequest workflows.

        This method does not grant general Location access.
        The calling ServiceRequest workflow must establish
        authorization over the referenced target independently.
        """

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id,
        )

        if not isinstance(location_id, UUID):
            raise ValueError("A valid location_id is required.")

        location = self._get_location_record(
            location_id,
            business_id,
            client_id,
        )

        return location




    def _get_location_record(
        self,
        location_id,
        business_id,
        client_id,
    ):
        location = self.repository.get_by_id(
            location_id=location_id,
            business_id=business_id,
            client_id=client_id,
        )

        if location is None:
            raise ValueError("Location not found.")

        return location



    # ------------------------------------------
    # LIST LOCATIONS
    # ------------------------------------------

    def list_locations(
        self,
        business_id: str,
        client_id: str,
        actor_context:ActorContext
    ):
        """Retrieve all locations belonging to one tenant."""

        self.authorization_policy.authorize_location_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )

        return self.repository.list_by_tenant(
            business_id,
            client_id
        )




    # ------------------------------------------
    # DEACTIVATE LOCATION
    # ------------------------------------------

    def deactivate_location(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext
    ):
        """Deactivate a location without deleting its record."""

        if not isinstance(actor_context, ActorContext):
            raise ValueError("A valid ActorContext is required")

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        self.authorization_policy.authorize_location_action(
            actor=actor_context,
            permission=Permission.LOCATION_DEACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_location_id=location_id,
        )

        # STEP 1: Retrieve the existing location.

        location = self._get_location_record(
            location_id,
            business_id,
            client_id
        )

        if location is None:
            raise ValueError(
                "Location does not exist within this tenant"
            )

        # STEP 2: Handle an already inactive location.

        if not location.is_active:
            return location

        # STEP 3: Retrieve all locations belonging to this tenant.

        tenant_locations = self.repository.list_by_tenant(
            business_id,
            client_id
        )

        # STEP 4: Find active direct children.

        active_children = [
            child
            for child in tenant_locations
            if (
                child.parent_location_id == location_id
                and child.is_active
            )
        ]

        if active_children:
            raise ValueError(
                "Cannot deactivate location while active "
                "child locations exist"
            )

        # STEP 5: Construct a fresh immutable record.

        updated_data = location.model_dump()

        updated_data["is_active"] = False
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_location = LocationRecord(**updated_data)

        # STEP 6: Persist the updated record.

        # STEP 6: Persist the updated record.

        saved_location = self.repository.update(
            location,
            updated_location
        )

        # STEP 7: Record the activity.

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
            action="location_deactivated",
            category=ActivityCategory.LOCATION,
            entity_type="location",
            entity_id=str(saved_location.location_id),
            description=f"Location '{saved_location.name}' was deactivated.",
            changes={
                "is_active": {
                    "old": True,
                    "new": False
                }
            }
        )

        return saved_location




# ------------------------------------------
# ACTIVATE LOCATION
# ------------------------------------------

    def activate_location(
        self,
        location_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext
    ):
        """Reactivate an inactive location without deleting its record."""

        if not isinstance(actor_context, ActorContext):
            raise ValueError("A valid ActorContext is required")

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )


        self.authorization_policy.authorize_location_action(
            actor=actor_context,
            permission=Permission.LOCATION_ACTIVATE,
            business_id=business_id,
            client_id=client_id,
            target_location_id=location_id,
        )

        # STEP 1: Retrieve the existing location.

        location = self._get_location_record(
            location_id,
            business_id,
            client_id
        )

        if location is None:
            raise ValueError(
                "Location does not exist within this tenant"
            )

        # STEP 2: Handle an already active location.

        if location.is_active:
            return location

        # STEP 3: Validate the parent hierarchy, if one exists.

        if location.parent_location_id is not None:
            self.validate_parent_hierarchy(
                location_id=location_id,
                parent_location_id=location.parent_location_id,
                business_id=business_id,
                client_id=client_id
            )

        # STEP 4: Construct a fresh immutable record.

        updated_data = location.model_dump()

        updated_data["is_active"] = True
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_location = LocationRecord(**updated_data)

        # STEP 5: Persist the updated record.

        saved_location = self.repository.update(
            location,
            updated_location
        )

        # STEP 6: Record the activity.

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
            action="location_activated",
            category=ActivityCategory.LOCATION,
            entity_type="location",
            entity_id=str(saved_location.location_id),
            description=f"Location '{saved_location.name}' was activated.",
            changes={
                "is_active": {
                    "old": False,
                    "new": True
                }
            }
        )

        return saved_location



