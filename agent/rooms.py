
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityCategory
from agent.activity_log_service import ActivityLogService
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.locations import LocationService, InMemoryLocationRepository
from agent.tenant_membership import TenantMembershipRole
from agent.room_authorization_policy import RoomAuthorizationPolicy
from agent.permissions import Permission
from agent.user_repository import InMemoryUserRepository
from agent.staff_repository import InMemoryStaffRepository
from agent.departments import InMemoryDepartmentRepository, DepartmentService
from agent.tenant_membership_repository import InMemoryTenantMembershipRepository
from agent.staff_authorization_policy import StaffAuthorizationPolicy
from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.work_assignment_repository import InMemoryWorkAssignmentRepository
from agent.work_assignment_service import WorkAssignmentService
from agent.work_assignment_authorization import WorkAssignmentAuthorizationPolicy
from agent.task_schedule_occurrence_authorization_policy import TaskScheduleOccurrenceAuthorizationPolicy
from agent.task_schedule_authorization_policy import TaskScheduleAuthorizationPolicy
from agent.scheduler_capability import SchedulerCapability
from agent.task_schedule_occurrence_service import TaskScheduleOccurrenceService
from agent.task_schedule_occurrence_repository import InMemoryTaskScheduleOccurrenceRepository
from agent.task_schedule_repository import InMemoryTaskScheduleRepository
from agent.task_schedule_service import TaskScheduleService
from agent.guest_session_repository import InMemoryGuestSessionRepository
from agent.guest_session_service import GuestSessionService
from agent.service_request_authorization_policy import ServiceRequestAuthorizationPolicy
from agent.service_requests import InMemoryServiceRequestRecordRepository, ServiceRequestService
from agent.operational_task_authorization import OperationalTaskAuthorizationPolicy
from agent.operational_tasks import InMemoryOperationalTaskRepository, OperationalTaskService
from agent.session_repository import InMemorySessionRepository
from agent.session_service import SessionService
from agent.security.password_hasher import PasswordHasher
from agent.security.authentication_service import AuthenticationService
from agent.actor_resolution_service import ActorResolutionService

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from agent.staff_service import StaffService
from agent.authorization_service import AuthorizationService
from agent.location_authorization_policy import LocationAuthorizationPolicy
from agent.tenant_membership_service import TenantMembershipService
from agent.user_service import UserService
from agent.task_schedule_runner import TaskScheduleRunner


# ------------------------------------------
# ENUMS
# ------------------------------------------

class OccupancyStatus(str, Enum):
    VACANT = "vacant"
    RESERVED = "reserved"
    OCCUPIED = "occupied"


class HousekeepingStatus(str, Enum):
    DIRTY = "dirty"
    CLEANING = "cleaning"
    CLEANED = "cleaned"
    INSPECTED = "inspected"
    READY = "ready"


class RoomAvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    OUT_OF_ORDER = "out_of_order"




class RoomCreate(BaseModel):

    """
    Input for creating a Room.

    Tenant identifiers and generated identity are supplied
    by the backend, not by the caller.
    """

    model_config = ConfigDict(extra="forbid")

    room_number: str = Field(min_length=1, max_length=30)

    # Temporary until RoomType is implemented
    room_type_id: Optional[UUID] = None

    location_id: Optional[UUID] = None
    #floor: Optional[str] = Field(default=None, max_length=30)

    # Initial operational states must be explicit.
    occupancy_status: OccupancyStatus
    housekeeping_status: HousekeepingStatus
    availability_status: RoomAvailabilityStatus

    out_of_order_reason: Optional[str] = Field(
        default=None,
        max_length=500
    )

    @field_validator("room_number")
    @classmethod
    def validate_room_number(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Room number cannot be empty")

        return value

    @field_validator("out_of_order_reason")
    @classmethod
    def normalize_out_of_order_reason(cls, value):
        if value is None:
            return None

        value = value.strip()

        return value or None

    @model_validator(mode="after")
    def validate_initial_availability(self):

        if self.availability_status == RoomAvailabilityStatus.OUT_OF_ORDER:

            if (
                not self.out_of_order_reason
                or not self.out_of_order_reason.strip()
            ):
                raise ValueError(
                    "Out-of-order rooms require a reason"
                )

        elif self.out_of_order_reason is not None:

            raise ValueError(
                "Out-of-order reason is only valid "
                "for out-of-order rooms"
            )

        return self



# ------------------------------------------
# ROOM ENTITY
# ------------------------------------------

class RoomRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # Identity
    room_id: UUID

    # Tenant ownership
    business_id: str
    client_id: str

    # Room information
    room_number: str

    # Temporary until RoomType is implemented
    room_type_id: Optional[UUID] = None

    # Physical location
    location_id: Optional[UUID] = None
    #floor: Optional[str] = None

    # Independent status dimensions
    occupancy_status: OccupancyStatus
    housekeeping_status: HousekeepingStatus
    availability_status: RoomAvailabilityStatus

    # Out-of-order information
    out_of_order_reason: Optional[str] = None
    out_of_order_since: Optional[datetime] = None

    # Status tracking
    availability_updated_at: datetime
    availability_updated_by_id: Optional[str] = None

    status_updated_at: datetime

    # Entity timestamps
    created_at: datetime
    updated_at: datetime

    # --------------------------------------
    # VALIDATION 1: REQUIRED STRINGS
    # --------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "room_number"
    )
    @classmethod
    def validate_non_empty_strings(cls, value):

        if not value.strip():
            raise ValueError("This field cannot be empty")

        return value.strip()

    # --------------------------------------
    # VALIDATION 2: UTC TIMESTAMPS
    # --------------------------------------

    @field_validator(
        "availability_updated_at",
        "out_of_order_since",
        "status_updated_at",
        "created_at",
        "updated_at"
    )
    @classmethod
    def validate_utc_timestamps(cls, value):

        if value is None:
            return value

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Timestamps must be timezone-aware"
            )

        return value.astimezone(timezone.utc)

    # --------------------------------------
    # VALIDATION 3: TIMESTAMP ORDER
    # --------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        if self.status_updated_at < self.created_at:
            raise ValueError(
                "status_updated_at cannot be earlier than created_at"
            )

        if self.availability_updated_at < self.created_at:
            raise ValueError(
                "availability_updated_at cannot be earlier than created_at"
            )

        return self

    # --------------------------------------
    # VALIDATION 4: OUT-OF-ORDER CONSISTENCY
    # --------------------------------------

    @model_validator(mode="after")
    def validate_availability_state(self):

        if self.availability_status == RoomAvailabilityStatus.OUT_OF_ORDER:

            if not self.out_of_order_reason or not self.out_of_order_reason.strip():
                raise ValueError(
                    "Out-of-order rooms require a reason"
                )

            if self.out_of_order_since is None:
                raise ValueError(
                    "Out-of-order rooms require out_of_order_since"
                )

        else:

            if (
                self.out_of_order_reason is not None
                or self.out_of_order_since is not None
            ):
                raise ValueError(
                    "Out-of-order details are only valid "
                    "for out-of-order rooms"
                )

        return self


# ------------------------------------------
# IN-MEMORY ROOM STORAGE
# ------------------------------------------

ROOMS = []


# ------------------------------------------
# ROOM REPOSITORY
# ------------------------------------------

class InMemoryRoomRepository:
    """
    Handles Room storage and retrieval.

    Enforces tenant-scoped room-number uniqueness.
    Does not contain Room business lifecycle rules.
    """

    def __init__(self, storage=None):
        self.storage = storage if storage is not None else []

    # --------------------------------------
    # ADD ROOM
    # --------------------------------------

    def add(self, room: RoomRecord):
        """
        Store a new RoomRecord.

        Enforces:
        1. Unique room_id
        2. Unique room number within a tenant
        """

        if not isinstance(room, RoomRecord):
            raise TypeError("Expected a RoomRecord instance")

        for existing in self.storage:

            if existing.room_id == room.room_id:
                raise ValueError("Duplicate room ID")

            if (
                existing.business_id == room.business_id
                and existing.client_id == room.client_id
                and existing.room_number == room.room_number
            ):
                raise ValueError(
                    "Room number already exists for this client"
                )

        self.storage.append(room)

        return room

    # --------------------------------------
    # GET ROOM BY ID
    # --------------------------------------

    def get_by_id(self, room_id, business_id, client_id):
        """
        Retrieve a room by ID within its tenant.
        """

        for room in self.storage:

            if (
                room.room_id == room_id
                and room.business_id == business_id
                and room.client_id == client_id
            ):
                return room

        return None

    # --------------------------------------
    # GET ROOM BY NUMBER
    # --------------------------------------

    def get_by_number(self, room_number, business_id, client_id):
        """
        Resolve a room number within a specific tenant.
        """

        for room in self.storage:

            if (
                room.room_number == room_number
                and room.business_id == business_id
                and room.client_id == client_id
            ):
                return room

        return None

    # --------------------------------------
    # LIST ROOMS BY TENANT
    # --------------------------------------

    def list_by_tenant(self, business_id, client_id):
        """
        Retrieve all rooms belonging to one tenant.
        """

        return [
            room
            for room in self.storage
            if (
                room.business_id == business_id
                and room.client_id == client_id
            )
        ]


    
    # --------------------------------------
    # UPDATE ROOM
    # --------------------------------------

    def update(
        self,
        existing_room: RoomRecord,
        updated_room: RoomRecord,
    ) -> RoomRecord:
        """
        Replace an existing immutable RoomRecord.

        Repository responsibilities:
        1. Validate record types.
        2. Preserve room identity.
        3. Preserve tenant ownership.
        4. Replace the existing stored record.
        """

        if not isinstance(existing_room, RoomRecord):
            raise TypeError(
                "Expected an existing RoomRecord instance"
            )

        if not isinstance(updated_room, RoomRecord):
            raise TypeError(
                "Expected an updated RoomRecord instance"
            )

        # Room identity and tenant ownership are immutable.
        if (
            existing_room.room_id != updated_room.room_id
            or existing_room.business_id != updated_room.business_id
            or existing_room.client_id != updated_room.client_id
        ):
            raise ValueError(
                "Room identity and tenant ownership cannot be changed"
            )

        # Find the existing record within its tenant.
        index = next(
            (
                i
                for i, room in enumerate(self.storage)
                if (
                    room.room_id == existing_room.room_id
                    and room.business_id == existing_room.business_id
                    and room.client_id == existing_room.client_id
                )
            ),
            None,
        )

        if index is None:
            raise ValueError(
                "Room does not exist in repository"
            )

        # Prevent replacing a record using stale data.
        if self.storage[index] != existing_room:
            raise ValueError(
                "Room record has changed since it was retrieved"
            )

        self.storage[index] = updated_room

        return updated_room



# ------------------------------------------
# SHARED REPOSITORY INSTANCE
# ------------------------------------------

room_repository = InMemoryRoomRepository(ROOMS)


class RoomService:
    """
    Coordinates Room business operations.

    The service creates validated RoomRecord entities
    and delegates storage to the repository.
    """

    def __init__(self, repository, location_service: LocationService, activity_log_service: ActivityLogService, authorization_policy: RoomAuthorizationPolicy):
        self.repository = repository
        self.location_service=location_service
        self.activity_log_service=activity_log_service
        self.authorization_policy=authorization_policy


    # --------------------------------------
    # CREATE ROOM
    # --------------------------------------

    def create_room(
        self,
        data: RoomCreate,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext
    ):
        if not isinstance(actor_context, ActorContext):
            raise ValueError("A valid ActorContext is required")

        print("\n========== ROOM CREATION DEBUG ==========")
        print("Business ID:", business_id)
        print("Client ID:", client_id)
        print("Actor type:", actor_context.actor_type)
        print("Actor ID:", actor_context.actor_id)
        print("Staff role:", actor_context.staff_role)
        print("Membership role:", actor_context.tenant_membership_role)
        print("Requested permission:", Permission.ROOM_CREATE)
        print("=========================================\n")

        print("DEBUG 1: Entering RoomService.create_room")

        print("CHECKPOINT 1: Before room authorization")
        self.authorization_policy.authorize_room_action(
            actor=actor_context,
            permission=Permission.ROOM_CREATE,
            business_id=business_id,
            client_id=client_id
        )
        print("CHECKPOINT 2: Room authorization PASSED")

        print("DEBUG 2: Room authorization completed")

        now = datetime.now(timezone.utc)

        if data.location_id is not None:
            print("DEBUG 10: Starting location lookup")
            print("Requested location ID:", data.location_id)
            print("CHECKPOINT 3: Before location lookup")
            print("Location ID:", data.location_id)


            location = self.location_service.get_location(
                location_id=data.location_id,
                business_id=business_id,
                client_id=client_id,
                actor_context=actor_context
            )
            print("CHECKPOINT 4: Location lookup PASSED")
            print("Location:", location.name)
            print("Location active:", location.is_active)

            print("DEBUG 11: Location lookup completed")
            print("Location found:", location)

            if not location.is_active:
                raise ValueError(
                    "Cannot assign a room to an inactive location"
                )
        print("CHECKPOINT 5: Before RoomRecord construction")

        room = RoomRecord(
            room_id=uuid4(),

            business_id=business_id,
            client_id=client_id,

            room_number=data.room_number,

            room_type_id=data.room_type_id,
            location_id=data.location_id,
            #floor=data.floor,

            occupancy_status=data.occupancy_status,
            housekeeping_status=data.housekeeping_status,
            availability_status=data.availability_status,

            out_of_order_reason=data.out_of_order_reason,
            out_of_order_since=(
                now
                if data.availability_status
                == RoomAvailabilityStatus.OUT_OF_ORDER
                else None
            ),

            availability_updated_at=now,
            availability_updated_by_id=actor_context.actor_id,

            status_updated_at=now,

            created_at=now,
            updated_at=now
        )
        print("CHECKPOINT 6: Before repository.add")
        saved_room = self.repository.add(room)
        print("CHECKPOINT 7: Room saved successfully")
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
            action="room_created",
            category=ActivityCategory.ROOM,
            entity_type="room",
            entity_id=str(saved_room.room_id),
            description=f"Room '{saved_room.room_number}' was created.",
            changes={
                "room_number": {
                    "old": None,
                    "new": saved_room.room_number
                },
                "room_type_id": {
                    "old": None,
                    "new": (
                        str(saved_room.room_type_id)
                        if saved_room.room_type_id is not None
                        else None
                    )
                },
                "location_id": {
                    "old": None,
                    "new": (
                        str(saved_room.location_id)
                        if saved_room.location_id is not None
                        else None
                    )
                },
                "occupancy_status": {
                    "old": None,
                    "new": saved_room.occupancy_status.value
                },
                "housekeeping_status": {
                    "old": None,
                    "new": saved_room.housekeeping_status.value
                },
                "availability_status": {
                    "old": None,
                    "new": saved_room.availability_status.value
                }
            }
        )
        print("CHECKPOINT 8: Activity log saved successfully")

        return saved_room

    # --------------------------------------
    # GET ROOM BY ID
    # --------------------------------------

    def get_room_by_id(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext
    ):

        self.authorization_policy.authorize_room_action(
            actor=actor_context,
            permission=Permission.ROOM_VIEW,
            business_id=business_id,
            client_id=client_id,
            target_room_id=room_id
        )

        return self.repository.get_by_id(
            room_id,
            business_id,
            client_id
        )

    # --------------------------------------
    # GET ROOM BY NUMBER
    # --------------------------------------

    def get_room_by_number(
        self,
        room_number: str,
        business_id: str,
        client_id: str,
        actor_context:ActorContext
    ):

        self.authorization_policy.authorize_room_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id
        )

        return self.repository.get_by_number(
            room_number,
            business_id,
            client_id
        )


    def get_room_for_guest_service_request(
        self,
        room_number: str,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
    ):
        """
        Resolve a room for a guest service request.

        This method only performs a tenant-scoped room lookup.
        The guest's authority over the resolved room is verified
        separately by ServiceRequestAuthorizationPolicy.
        """

        # 1. Validate actor context.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        # 2. Only guest actors can use this lookup.
        if actor_context.actor_type != ActivityActorType.GUEST:
            raise AuthorizationError()

        # 3. Ensure the guest actor belongs to the requested tenant.
        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 4. Resolve the room within the specified tenant.
        return self.repository.get_by_number(
            room_number,
            business_id,
            client_id,
        )

    # --------------------------------------
    # LIST ROOMS
    # --------------------------------------

    def list_rooms(
        self,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext
    ):

        self.authorization_policy.authorize_room_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id
        )


        return self.repository.list_by_tenant(
            business_id,
            client_id
        )




    
    # --------------------------------------
    # GET AUTHORIZED ROOM FOR STATUS UPDATE
    # --------------------------------------

    def _get_room_for_status_update(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
        permission: Permission,
    ) -> RoomRecord:
        """
        Retrieve a tenant-scoped Room after authorization
        for a particular status update.
        """

        if not isinstance(actor_context, ActorContext):
            raise TypeError(
                "actor_context must be an ActorContext"
            )

        if not isinstance(room_id, UUID):
            raise ValueError("Invalid room_id")

        self.authorization_policy.authorize_room_action(
            actor=actor_context,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
            target_room_id=room_id,
        )

        room = self.repository.get_by_id(
            room_id,
            business_id,
            client_id,
        )

        if room is None:
            raise ValueError(
                "Room not found within this tenant"
            )

        return room

    # --------------------------------------
    # PERSIST ROOM STATUS UPDATE
    # --------------------------------------

    def _persist_room_status_update(
        self,
        existing_room: RoomRecord,
        *,
        actor_context: ActorContext,
        field_updates: dict,
        audit_changes: dict,
        action: str,
        description: str,
        status_dimension: str,
        metadata: dict | None = None,
        update_availability_tracking: bool = False,
    ) -> RoomRecord:
        """
        Build, persist and audit an immutable RoomRecord update.

        If audit logging fails, attempt to restore the
        previously stored RoomRecord.
        """

        now = datetime.now(timezone.utc)

        # 1. Start with the existing immutable record.
        updated_data = existing_room.model_dump()

        # 2. Apply only the requested domain changes.
        updated_data.update(field_updates)

        # 3. Update common timestamps.
        updated_data["status_updated_at"] = now
        updated_data["updated_at"] = now

        # 4. Update availability-specific tracking only
        # when availability itself is being modified.
        if update_availability_tracking:
            updated_data["availability_updated_at"] = now
            updated_data["availability_updated_by_id"] = (
                actor_context.actor_id
            )

        # 5. Construct and validate a fresh RoomRecord.
        updated_room = RoomRecord.model_validate(
            updated_data
        )

        # 6. Persist the immutable replacement.
        saved_room = self.repository.update(
            existing_room,
            updated_room,
        )

        # 7. Write the audit event.
        try:
            self.activity_log_service.log_activity(
                business_id=saved_room.business_id,
                client_id=saved_room.client_id,

                actor_type=actor_context.actor_type,
                actor_id=actor_context.actor_id,
                user_id=actor_context.user_id,
                staff_id=actor_context.staff_id,
                platform_admin_id=actor_context.platform_admin_id,
                guest_session_id=actor_context.guest_session_id,
                tenant_membership_id=actor_context.tenant_membership_id,
                tenant_membership_role=actor_context.tenant_membership_role,

                action=action,
                category=ActivityCategory.ROOM,

                entity_type="room",
                entity_id=str(saved_room.room_id),

                description=description,

                changes=audit_changes,

                metadata={
                    "room_number": saved_room.room_number,
                    "status_dimension": status_dimension,
                    **(metadata or {}),
                },
            )

        except Exception:
            # Attempt to restore the original record if
            # audit logging fails.
            try:
                self.repository.update(
                    saved_room,
                    existing_room,
                )
            except Exception as rollback_error:
                raise RuntimeError(
                    "Room status update failed during audit logging, "
                    "and repository rollback also failed."
                ) from rollback_error

            raise

        return saved_room



    
    # --------------------------------------
    # UPDATE OCCUPANCY STATUS
    # --------------------------------------

    def update_occupancy_status(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
        occupancy_status: OccupancyStatus,
        *,
        actor_context: ActorContext,
    ) -> RoomRecord:
        """
        Update a Room's occupancy status.

        Requires ROOM_UPDATE_OCCUPANCY permission.
        """

        # 1. Retrieve and authorize the target room.
        room = self._get_room_for_status_update(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.ROOM_UPDATE_OCCUPANCY,
        )

        # 2. Validate the requested status.
        if not isinstance(occupancy_status, OccupancyStatus):
            raise ValueError(
                "Invalid occupancy status"
            )

        # 3. Avoid unnecessary writes and audit events.
        if room.occupancy_status == occupancy_status:
            return room

        # 4. Prepare the audit changes.
        audit_changes = {
            "occupancy_status": {
                "old": room.occupancy_status.value,
                "new": occupancy_status.value,
            }
        }

        # 5. Persist and audit the update.
        return self._persist_room_status_update(
            room,
            actor_context=actor_context,

            field_updates={
                "occupancy_status": occupancy_status,
            },

            audit_changes=audit_changes,

            action="room_occupancy_status_updated",

            description=(
                f"Occupancy status for room "
                f"'{room.room_number}' changed from "
                f"'{room.occupancy_status.value}' to "
                f"'{occupancy_status.value}'."
            ),

            status_dimension="occupancy",
        )




    
    # --------------------------------------
    # UPDATE HOUSEKEEPING STATUS
    # --------------------------------------

    def update_housekeeping_status(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
        housekeeping_status: HousekeepingStatus,
        *,
        actor_context: ActorContext,
    ) -> RoomRecord:
        """
        Update a Room's housekeeping status.

        Requires ROOM_UPDATE_HOUSEKEEPING permission.
        """

        # 1. Retrieve and authorize the target room.
        room = self._get_room_for_status_update(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.ROOM_UPDATE_HOUSEKEEPING,
        )

        # 2. Validate the requested status.
        if not isinstance(housekeeping_status, HousekeepingStatus):
            raise ValueError(
                "Invalid housekeeping status"
            )

        # 3. Avoid unnecessary writes and audit events.
        if room.housekeeping_status == housekeeping_status:
            return room

        # 4. Prepare the audit changes.
        audit_changes = {
            "housekeeping_status": {
                "old": room.housekeeping_status.value,
                "new": housekeeping_status.value,
            }
        }

        # 5. Persist and audit the update.
        return self._persist_room_status_update(
            room,
            actor_context=actor_context,

            field_updates={
                "housekeeping_status": housekeeping_status,
            },

            audit_changes=audit_changes,

            action="room_housekeeping_status_updated",

            description=(
                f"Housekeeping status for room "
                f"'{room.room_number}' changed from "
                f"'{room.housekeeping_status.value}' to "
                f"'{housekeeping_status.value}'."
            ),

            status_dimension="housekeeping",
        )




    
    # --------------------------------------
    # UPDATE AVAILABILITY STATUS
    # --------------------------------------

    def update_availability_status(
        self,
        room_id: UUID,
        business_id: str,
        client_id: str,
        availability_status: RoomAvailabilityStatus,
        out_of_order_reason: str | None = None,
        *,
        actor_context: ActorContext,
    ) -> RoomRecord:
        """
        Update a Room's availability status.

        Requires ROOM_UPDATE_AVAILABILITY permission.

        An out-of-order reason is mandatory when moving
        a Room into OUT_OF_ORDER status.
        """

        # 1. Retrieve and authorize the target room.
        room = self._get_room_for_status_update(
            room_id=room_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.ROOM_UPDATE_AVAILABILITY,
        )

        # 2. Validate the requested status.
        if not isinstance(
            availability_status,
            RoomAvailabilityStatus
        ):
            raise ValueError(
                "Invalid room availability status"
            )

        # 3. Normalize the reason.
        if out_of_order_reason is not None:
            if not isinstance(out_of_order_reason, str):
                raise ValueError(
                    "Out-of-order reason must be a string"
                )

            out_of_order_reason = (
                out_of_order_reason.strip() or None
            )

            if (
                out_of_order_reason is not None
                and len(out_of_order_reason) > 500
            ):
                raise ValueError(
                    "Out-of-order reason cannot exceed 500 characters"
                )

        # 4. Prepare out-of-order information.
        if availability_status == RoomAvailabilityStatus.OUT_OF_ORDER:

            # When the room is already out of order and no
            # replacement reason is supplied, preserve its
            # existing reason.
            reason = (
                out_of_order_reason
                if out_of_order_reason is not None
                else room.out_of_order_reason
            )

            if not reason:
                raise ValueError(
                    "Out-of-order rooms require a reason"
                )

            # Preserve the original timestamp if the Room
            # is already out of order.
            out_of_order_since = (
                room.out_of_order_since
                if room.availability_status
                == RoomAvailabilityStatus.OUT_OF_ORDER
                else datetime.now(timezone.utc)
            )

        else:
            # A reason is only valid for out-of-order rooms.
            if out_of_order_reason is not None:
                raise ValueError(
                    "Out-of-order reason is only valid "
                    "for out-of-order rooms"
                )

            reason = None
            out_of_order_since = None

        # 5. Check whether anything actually changed.
        if (
            room.availability_status == availability_status
            and room.out_of_order_reason == reason
            and room.out_of_order_since == out_of_order_since
        ):
            return room

        # 6. Build the field updates.
        field_updates = {
            "availability_status": availability_status,
            "out_of_order_reason": reason,
            "out_of_order_since": out_of_order_since,
        }

        # 7. Build precise audit changes.
        audit_changes = {}

        if room.availability_status != availability_status:
            audit_changes["availability_status"] = {
                "old": room.availability_status.value,
                "new": availability_status.value,
            }

        if room.out_of_order_reason != reason:
            audit_changes["out_of_order_reason"] = {
                "old": room.out_of_order_reason,
                "new": reason,
            }

        # 8. Persist and audit the update.
        return self._persist_room_status_update(
            room,
            actor_context=actor_context,

            field_updates=field_updates,

            audit_changes=audit_changes,

            action="room_availability_status_updated",

            description=(
                f"Availability status for room "
                f"'{room.room_number}' changed from "
                f"'{room.availability_status.value}' to "
                f"'{availability_status.value}'."
            ),

            status_dimension="availability",

            metadata={
                "out_of_order_reason": reason,
            },

            update_availability_tracking=True,
        )






# Activity logging
# Activity logging
# activity_log_repository = InMemoryActivityLogRepository()
# activity_log_service = ActivityLogService(activity_log_repository)


# # Shared authorization and identity services
# authorization_service = AuthorizationService()

# # Reuse your already-initialized service instances here.
# # Do not pass the service classes.
# # staff_service = ...
# # tenant_membership_service = ...


# # Location service
# location_repository = InMemoryLocationRepository()

# location_authorization_policy = LocationAuthorizationPolicy(
#     authorization_service=authorization_service,
#     staff_service=staff_service,
#     tenant_membership_service=tenant_membership_service,
#     location_repository=location_repository
# )

# location_service = LocationService(
#     location_repository,
#     activity_log_service,
#     location_authorization_policy
# )


# # Room service
# room_authorization_policy = RoomAuthorizationPolicy(
#     authorization_service=authorization_service,
#     staff_service=staff_service,
#     tenant_membership_service=tenant_membership_service,
#     room_repository=room_repository
# )

# room_service = RoomService(
#     room_repository,
#     location_service,
#     activity_log_service,
#     room_authorization_policy
# )


# --------------------------------------------------
# 1. Repositories
# --------------------------------------------------

# --------------------------------------------------
# 1. Repositories
# --------------------------------------------------

user_repository = InMemoryUserRepository()
staff_repository = InMemoryStaffRepository()
department_repository = InMemoryDepartmentRepository()
tenant_membership_repository = InMemoryTenantMembershipRepository()

location_repository = InMemoryLocationRepository()
room_repository = InMemoryRoomRepository()


# --------------------------------------------------
# 2. Shared services
# --------------------------------------------------

activity_log_repository = InMemoryActivityLogRepository()
activity_log_service = ActivityLogService(activity_log_repository)
work_assignment_repository = InMemoryWorkAssignmentRepository()
authorization_service = AuthorizationService()

user_service = UserService(user_repository)

tenant_membership_service = TenantMembershipService(
    membership_repository=tenant_membership_repository,
    user_service=user_service
)


# --------------------------------------------------
# 3. Authorization policies
# --------------------------------------------------

staff_authorization_policy = StaffAuthorizationPolicy(
    authorization_service=authorization_service,
    staff_repository=staff_repository
)

department_authorization_policy = DepartmentAuthorizationPolicy(
    authorization_service=authorization_service,
    staff_repository=staff_repository,
    department_repository=department_repository
)


# --------------------------------------------------
# 4. Department service
# --------------------------------------------------

department_service = DepartmentService(
    department_repository,
    activity_log_service,
    department_authorization_policy
)


# --------------------------------------------------
# 5. Staff service
# --------------------------------------------------

staff_service = StaffService(
    repository=staff_repository,
    department_service=department_service,
    activity_log_service=activity_log_service,
    user_service=user_service,
    staff_authorization_policy=staff_authorization_policy
)


# --------------------------------------------------
# 6. Location service
# --------------------------------------------------

location_authorization_policy = LocationAuthorizationPolicy(
    authorization_service=authorization_service,
    staff_service=staff_service,
    tenant_membership_service=tenant_membership_service,
    location_repository=location_repository
)

location_service = LocationService(
    location_repository,
    activity_log_service,
    location_authorization_policy
)


# --------------------------------------------------
# 7. Room service
# --------------------------------------------------

room_authorization_policy = RoomAuthorizationPolicy(
    authorization_service=authorization_service,
    staff_service=staff_service,
    tenant_membership_service=tenant_membership_service,
    room_repository=room_repository
)

room_service = RoomService(
    room_repository,
    location_service,
    activity_log_service,
    room_authorization_policy
)


task_schedule_repository = InMemoryTaskScheduleRepository()
guest_repository = InMemoryGuestSessionRepository()
service_repository = InMemoryServiceRequestRecordRepository()
operational_repository = InMemoryOperationalTaskRepository()
task_schedule_occurrence_repository = InMemoryTaskScheduleOccurrenceRepository()
service_request_record_repository = InMemoryServiceRequestRecordRepository()
session_repository = InMemorySessionRepository()



scheduler_capability = SchedulerCapability()


# 2. Create the Task Schedule authorization policy
task_schedule_authorization_policy = TaskScheduleAuthorizationPolicy(
    authorization_service=authorization_service,
    staff_service=staff_service,
    tenant_membership_service=tenant_membership_service,
    task_schedule_repository=task_schedule_repository,
)


task_schedule_service = TaskScheduleService(task_schedule_repository, department_service, room_service, location_service, activity_log_service, task_schedule_authorization_policy, scheduler_capability)
task_schedule_occurrence_authorization_policy = TaskScheduleOccurrenceAuthorizationPolicy(authorization_service, staff_service, tenant_membership_service, task_schedule_occurrence_repository)
task_schedule_occurrence_service = TaskScheduleOccurrenceService(task_schedule_occurrence_repository, activity_log_service, scheduler_capability, task_schedule_occurrence_authorization_policy)
guest_session_service = GuestSessionService(guest_repository)
service_authorization_policy = ServiceRequestAuthorizationPolicy(authorization_service, staff_service, guest_session_service)
request_service = ServiceRequestService(room_service, location_service, service_repository, activity_log_service, service_authorization_policy)
operational_authorization_policy = OperationalTaskAuthorizationPolicy(authorization_service,staff_service, work_assignment_repository)
operational_task_service= OperationalTaskService(operational_repository,department_service,location_service,room_service,request_service,task_schedule_occurrence_service,activity_log_service,operational_authorization_policy,task_schedule_service, work_assignment_repository)



task_schedule_runner = TaskScheduleRunner(
    task_schedule_service=task_schedule_service,
    occurrence_service=task_schedule_occurrence_service,
    operational_task_service=operational_task_service,
    scheduler_capability=scheduler_capability,
)




assignment_authorization_policy = WorkAssignmentAuthorizationPolicy(authorization_service, staff_service)
work_assignment_service = WorkAssignmentService(work_assignment_repository,operational_task_service, activity_log_service, staff_service, assignment_authorization_policy)

session_service = SessionService(
     session_repository=session_repository,
     user_service=user_service,
)
password_hasher = PasswordHasher()
authentication_service = AuthenticationService(
     user_service=user_service,
     password_hasher=password_hasher,
     session_service=session_service,
)


actor_resolution_service = ActorResolutionService(
     user_service=user_service,
     staff_service=staff_service,
     membership_service=tenant_membership_service,
     guest_session_service=guest_session_service
)

