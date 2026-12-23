
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.authorization_service import AuthorizationError
from agent.work_assignments import WorkAssignmentStatus
from agent.scheduler_capability import SchedulerCapability

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
)

from agent.activity_logs import ActivityActorType, ActivityCategory


# ------------------------------------------
# ENUMS
# ------------------------------------------

class OperationalTaskStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    AWAITING_VERIFICATION = "awaiting_verification"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class TaskPrioritySource(str, Enum):
    SYSTEM = "system"
    MANAGER_OVERRIDE = "manager_override"


class TaskSourceType(str, Enum):
    MANUAL = "manual"
    SERVICE_REQUEST = "service_request"
    TASK_SCHEDULE = "task_schedule"
    SYSTEM_EVENT = "system_event"


# ------------------------------------------
# OPERATIONAL TASK RECORD
# ------------------------------------------

class OperationalTaskRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # Identity
    task_id: UUID

    # Tenant ownership
    business_id: str
    client_id: str

    # Department ownership
    department_id: UUID

    # Optional physical target
    room_id: Optional[UUID] = None
    location_id: Optional[UUID] = None

    # Task information
    title: str
    description: Optional[str] = None

    # Priority
    priority: TaskPriority
    priority_source: TaskPrioritySource

    # Verification policy
    requires_verification: bool

    # Lifecycle
    status: OperationalTaskStatus

    # Source provenance
    source_type: TaskSourceType
    source_service_request_id: Optional[UUID] = None
    source_task_schedule_id: Optional[UUID] = None
    source_event_id: Optional[UUID] = None

    # Schedule occurrence idempotency reference
    source_schedule_occurrence_id: Optional[UUID] = None

    # Creator information
    created_by_type: ActivityActorType
    created_by_id: str

    # Entity timestamps
    created_at: datetime
    updated_at: datetime

    # Completion information
    completed_at: Optional[datetime] = None
    completed_by_id: Optional[str] = None
    completion_note: Optional[str] = None

    # Verification information
    verified_at: Optional[datetime] = None
    verified_by_id: Optional[str] = None
    verification_note: Optional[str] = None

    # Cancellation information
    cancelled_at: Optional[datetime] = None
    cancelled_by_type: Optional[ActivityActorType] = None
    cancelled_by_id: Optional[str] = None
    cancellation_reason: Optional[str] = None

    # ------------------------------------------
    # VALIDATION 1: REQUIRED STRINGS
    # ------------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "created_by_id",
        "title"
    )
    @classmethod
    def validate_non_empty_strings(cls, value):

        if not value.strip():
            raise ValueError("This field cannot be empty")

        return value.strip()

    @field_validator(
        "description",
        "completion_note",
        "verification_note",
        "completed_by_id",
        "verified_by_id",
        "cancelled_by_id",
        "cancellation_reason"
    )
    @classmethod
    def validate_optional_strings(cls, value):

        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError(
                    "This field cannot be empty when provided"
                )

        return value

    # ------------------------------------------
    # VALIDATION 2: PHYSICAL TARGET
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_physical_target(self):

        if self.room_id is not None and self.location_id is not None:
            raise ValueError(
                "A task cannot target both a room and a location"
            )

        return self

    # ------------------------------------------
    # VALIDATION 3: UTC TIMESTAMPS
    # ------------------------------------------

    @field_validator(
        "created_at",
        "updated_at",
        "completed_at",
        "verified_at",
        "cancelled_at"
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

    # ------------------------------------------
    # VALIDATION 4: TIMESTAMP ORDER
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        if self.completed_at and self.completed_at < self.created_at:
            raise ValueError(
                "completed_at cannot be earlier than created_at"
            )

        if self.verified_at and self.completed_at:
            if self.verified_at < self.completed_at:
                raise ValueError(
                    "verified_at cannot be earlier than completed_at"
                )

        if self.cancelled_at and self.cancelled_at < self.created_at:
            raise ValueError(
                "cancelled_at cannot be earlier than created_at"
            )

        return self

    # ------------------------------------------
    # VALIDATION 5: SOURCE PROVENANCE
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_source_provenance(self):

        primary_references = {
            TaskSourceType.SERVICE_REQUEST:
                self.source_service_request_id,

            TaskSourceType.TASK_SCHEDULE:
                self.source_task_schedule_id,

            TaskSourceType.SYSTEM_EVENT:
                self.source_event_id,
        }

        all_primary_references = [
            self.source_service_request_id,
            self.source_task_schedule_id,
            self.source_event_id,
        ]

        if self.source_type == TaskSourceType.MANUAL:

            if any(ref is not None for ref in all_primary_references):
                raise ValueError(
                    "Manual tasks cannot contain source references"
                )

            if self.source_schedule_occurrence_id is not None:
                raise ValueError(
                    "Manual tasks cannot contain schedule occurrence references"
                )

        else:

            expected_reference = primary_references[self.source_type]

            if expected_reference is None:
                raise ValueError(
                    f"{self.source_type.value} tasks require "
                    "their corresponding source reference"
                )

            if sum(ref is not None for ref in all_primary_references) != 1:
                raise ValueError(
                    "A task must have exactly one primary source reference"
                )

        # Schedule-specific occurrence validation.

        if self.source_type == TaskSourceType.TASK_SCHEDULE:

            if self.source_schedule_occurrence_id is None:
                raise ValueError(
                    "Scheduled tasks require a schedule occurrence reference"
                )

        elif self.source_schedule_occurrence_id is not None:

            raise ValueError(
                "Only scheduled tasks can contain a schedule occurrence reference"
            )

        return self
    # ------------------------------------------
    # VALIDATION 6: COMPLETION CONSISTENCY
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_completion_state(self):

        if bool(self.completed_at) != bool(self.completed_by_id):
            raise ValueError(
                "completed_at and completed_by_id "
                "must be provided together"
            )

        if self.completion_note and not self.completed_at:
            raise ValueError(
                "Completion notes require completion metadata"
            )

        if self.status in (
            OperationalTaskStatus.OPEN,
            OperationalTaskStatus.IN_PROGRESS
        ):

            if self.completed_at or self.completed_by_id:
                raise ValueError(
                    "Open and in-progress tasks cannot contain "
                    "completion metadata"
                )

        elif self.status == OperationalTaskStatus.AWAITING_VERIFICATION:

            if not self.completed_at or not self.completed_by_id:
                raise ValueError(
                    "Tasks awaiting verification require "
                    "completion submission metadata"
                )

        elif self.status == OperationalTaskStatus.COMPLETED:

            if not self.completed_at or not self.completed_by_id:
                raise ValueError(
                    "Completed tasks require completion metadata"
                )

        return self

    # ------------------------------------------
    # VALIDATION 7: VERIFICATION CONSISTENCY
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_verification_state(self):

        if bool(self.verified_at) != bool(self.verified_by_id):
            raise ValueError(
                "verified_at and verified_by_id "
                "must be provided together"
            )

        if self.verification_note and not self.verified_at:
            raise ValueError(
                "Verification notes require verification metadata"
            )

        if self.verified_at and not self.completed_at:
            raise ValueError(
                "Verification requires completion submission metadata"
            )

        if self.status == OperationalTaskStatus.AWAITING_VERIFICATION:

            if not self.requires_verification:
                raise ValueError(
                    "Tasks without verification cannot await verification"
                )

            if self.verified_at or self.verified_by_id:
                raise ValueError(
                    "Tasks awaiting verification cannot contain "
                    "verification approval metadata"
                )

        if self.status == OperationalTaskStatus.COMPLETED:

            if self.requires_verification:
                if not self.verified_at or not self.verified_by_id:
                    raise ValueError(
                        "Tasks requiring verification must be "
                        "verified before completion"
                    )

            elif self.verified_at or self.verified_by_id:
                raise ValueError(
                    "Tasks without verification cannot contain "
                    "verification approval metadata"
                )

        if self.status == OperationalTaskStatus.CANCELLED:

            if self.verified_at or self.verified_by_id:
                raise ValueError(
                    "Cancelled tasks cannot contain verification "
                    "approval metadata"
                )

        return self

    # ------------------------------------------
    # VALIDATION 8: CANCELLATION CONSISTENCY
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_cancellation_state(self):

        if self.status == OperationalTaskStatus.CANCELLED:

            if not all([
                self.cancelled_at,
                self.cancelled_by_type,
                self.cancelled_by_id,
                self.cancellation_reason
            ]):
                raise ValueError(
                    "Cancelled tasks require cancellation "
                    "timestamp, actor and reason"
                )

        elif any([
            self.cancelled_at,
            self.cancelled_by_type,
            self.cancelled_by_id,
            self.cancellation_reason
        ]):

            raise ValueError(
                "Cancellation fields are only valid "
                "for cancelled tasks"
            )

        return self



# ------------------------------------------
# IN-MEMORY OPERATIONAL TASK REPOSITORY
# ------------------------------------------

class InMemoryOperationalTaskRepository:
    """
    Stores immutable OperationalTaskRecord domain objects.

    This repository handles storage and retrieval only.
    Business lifecycle rules belong in OperationalTaskService.
    """

    def __init__(self, storage=None):
        self.storage = storage if storage is not None else []

    def add(self, task: OperationalTaskRecord):
        """Store a new domain record."""

        if not isinstance(task, OperationalTaskRecord):
            raise TypeError(
                "Expected an OperationalTaskRecord instance"
            )

        if any(
            item.task_id == task.task_id
            for item in self.storage
        ):
            raise ValueError("Duplicate task ID")


        if task.source_schedule_occurrence_id is not None:
            existing_task = self.get_by_schedule_occurrence(
                source_schedule_occurrence_id=(
                    task.source_schedule_occurrence_id
                ),
                business_id=task.business_id,
                client_id=task.client_id,
            )

            if existing_task is not None:
                raise ValueError(
                    "A task already exists for this schedule occurrence"
                )

        self.storage.append(task)

        return task

    def get_by_id(
        self,
        task_id,
        business_id,
        client_id
    ):
        """Retrieve a task within its tenant."""

        for task in self.storage:
            if (
                task.task_id == task_id
                and task.business_id == business_id
                and task.client_id == client_id
            ):
                return task

        return None


    def get_by_schedule_occurrence(
        self,
        source_schedule_occurrence_id,
        business_id,
        client_id,
    ):
        """Retrieve a scheduled task within its tenant."""

        for task in self.storage:
            if (
                task.source_schedule_occurrence_id
                == source_schedule_occurrence_id
                and task.business_id == business_id
                and task.client_id == client_id
            ):
                return task

        return None





    def list_by_tenant(self, business_id, client_id):
        """Retrieve all tasks belonging to one tenant."""

        return [
            task
            for task in self.storage
            if (
                task.business_id == business_id
                and task.client_id == client_id
            )
        ]

    def update(self, task, updated_task):
        """Replace an existing record without changing its identity."""

        if not isinstance(task, OperationalTaskRecord):
            raise TypeError(
                "Expected an OperationalTaskRecord instance"
            )

        if not isinstance(updated_task, OperationalTaskRecord):
            raise TypeError(
                "Expected an OperationalTaskRecord instance"
            )

        index = next(
            (
                i for i, item in enumerate(self.storage)
                if (
                    item.task_id == task.task_id
                    and item.business_id == task.business_id
                    and item.client_id == task.client_id
                )
            ),
            None
        )

        if index is None:
            raise ValueError(
                "Task does not exist in repository"
            )

        if (
            updated_task.task_id != task.task_id
            or updated_task.business_id != task.business_id
            or updated_task.client_id != task.client_id
        ):
            raise ValueError(
                "Task identity and tenant ownership cannot be changed"
            )

        if (
            updated_task.source_type != task.source_type
            or updated_task.source_service_request_id
            != task.source_service_request_id
            or updated_task.source_task_schedule_id
            != task.source_task_schedule_id
            or updated_task.source_event_id
            != task.source_event_id
            or updated_task.source_schedule_occurrence_id
            != task.source_schedule_occurrence_id
        ):
            raise ValueError(
                "Task source provenance cannot be changed"
            )

        self.storage[index] = updated_task

        return updated_task



class OperationalTaskService:

    def __init__(
        self,
        repository,
        department_service,
        location_service,
        room_service,
        request_service,
        occurrence_service,
        activity_log_service,
        authorization_policy,
        task_schedule_service,
        work_assignment_repository,
    ):
        self.repository = repository
        self.department_service = department_service
        self.location_service = location_service
        self.room_service = room_service
        self.request_service = request_service
        self.occurrence_service = occurrence_service
        self.activity_log_service = activity_log_service
        self.authorization_policy = authorization_policy
        self.task_schedule_service = task_schedule_service
        self.work_assignment_repository=work_assignment_repository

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


    def _log_task_activity(
        self,
        *,
        task: OperationalTaskRecord,
        actor_context: ActorContext,
        action: str,
        description: str,
        changes=None,
        reason=None,
        metadata=None,
    ):
        """
        Record an operational task activity with a complete actor snapshot.
        """

        return self.activity_log_service.log_activity(
            business_id=task.business_id,
            client_id=task.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,

            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,

            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,

            action=action,
            category=ActivityCategory.OPERATIONAL_TASK,

            entity_type="operational_task",
            entity_id=str(task.task_id),

            description=description,
            changes=changes,
            reason=reason,
            metadata=metadata,
        )


    def _validate_source_service_request(
        self,
        source_type,
        source_service_request_id,
        business_id,
        client_id
    ):
        if source_type == TaskSourceType.SERVICE_REQUEST:

            if source_service_request_id is None:
                raise ValueError(
                    "Service request ID is required for this task source"
                )

            request = self.request_service.record_repository.get_by_id(
                source_service_request_id,
                business_id,
                client_id
            )

            if request is None:
                raise ValueError(
                    "Source service request does not exist within this tenant"
                )

        elif source_service_request_id is not None:
            raise ValueError(
                "Service request ID is only allowed for SERVICE_REQUEST tasks"
            )


    def _validate_source_schedule_occurrence(
        self,
        source_type,
        source_task_schedule_id,
        source_schedule_occurrence_id,
        business_id,
        client_id,
    ):
        if source_type == TaskSourceType.TASK_SCHEDULE:

            if source_task_schedule_id is None:
                raise ValueError(
                    "Schedule ID is required for TASK_SCHEDULE tasks"
                )

            if source_schedule_occurrence_id is None:
                raise ValueError(
                    "Schedule occurrence ID is required for TASK_SCHEDULE tasks"
                )

            occurrence = self.occurrence_service.get_occurrence(
                occurrence_id=source_schedule_occurrence_id,
                business_id=business_id,
                client_id=client_id,
            )

            if occurrence.schedule_id != source_task_schedule_id:
                raise ValueError(
                    "Schedule occurrence does not belong to the specified schedule"
                )

        elif (
            source_task_schedule_id is not None
            or source_schedule_occurrence_id is not None
        ):
            raise ValueError(
                "Schedule references are only allowed for TASK_SCHEDULE tasks"
            )



    def _create_task_record(
        self,
        *,
        business_id,
        client_id,
        department_id,
        title,
        actor_context: ActorContext,
        requires_verification,
        room_id=None,
        location_id=None,
        description=None,
        priority=TaskPriority.NORMAL,
        priority_source=TaskPrioritySource.SYSTEM,
        source_type=TaskSourceType.MANUAL,
        source_service_request_id=None,
        source_task_schedule_id=None,
        source_event_id=None,
        source_schedule_occurrence_id=None,
    ):
        """
        Construct and persist a validated operational task.

        Source-specific authorization and validation must be completed
        by the calling workflow before invoking this helper.
        """

        # 1. Validate department.
        self.department_service.validate_active_department(
            department_id=department_id,
            business_id=business_id,
            client_id=client_id
        )

        # 2. Validate physical target combination.
        if room_id is not None and location_id is not None:
            raise ValueError(
                "A task cannot target both a room and a location"
            )

        # 3. Validate room, if supplied.
        if room_id is not None:

            room = self.room_service.get_room_by_id(
                room_id=room_id,
                business_id=business_id,
                client_id=client_id
            )

            if room is None:
                raise ValueError(
                    "Room does not exist within this tenant"
                )

        # 4. Validate location, if supplied.
        if location_id is not None:

            location = self.location_service.get_location(
                location_id=location_id,
                business_id=business_id,
                client_id=client_id,
                actor_context=actor_context
            )

            if location is None:
                raise ValueError(
                    "Location does not exist within this tenant"
                )

            if not location.is_active:
                raise ValueError(
                    "Inactive locations cannot receive new tasks"
                )

        # 5. Construct task record.
        now = datetime.now(timezone.utc)

        task = OperationalTaskRecord(
            task_id=uuid4(),
            business_id=business_id,
            client_id=client_id,
            department_id=department_id,
            room_id=room_id,
            location_id=location_id,
            title=title,
            description=description,
            priority=priority,
            priority_source=priority_source,
            requires_verification=requires_verification,
            status=OperationalTaskStatus.OPEN,
            source_type=source_type,
            source_service_request_id=source_service_request_id,
            source_task_schedule_id=source_task_schedule_id,
            source_event_id=source_event_id,
            source_schedule_occurrence_id=source_schedule_occurrence_id,
            created_by_type=actor_context.actor_type,
            created_by_id=actor_context.actor_id,
            created_at=now,
            updated_at=now
        )

        # 6. Persist task.
        #return self.repository.add(task)
        # 6. Persist task.
        saved_task = self.repository.add(task)

        # 7. Record task creation.
        self._log_task_activity(
            task=saved_task,
            actor_context=actor_context,
            action="created",
            description="Operational task created",
            changes={
                "status": {
                    "old": None,
                    "new": saved_task.status.value,
                }
            },
            metadata={
                "department_id": str(saved_task.department_id),
                "room_id": (
                    str(saved_task.room_id)
                    if saved_task.room_id else None
                ),
                "location_id": (
                    str(saved_task.location_id)
                    if saved_task.location_id else None
                ),
                "priority": saved_task.priority.value,
                "priority_source": saved_task.priority_source.value,
                "requires_verification": saved_task.requires_verification,
                "source_type": saved_task.source_type.value,
                "source_service_request_id": (
                    str(saved_task.source_service_request_id)
                    if saved_task.source_service_request_id else None
                ),
                "source_task_schedule_id": (
                    str(saved_task.source_task_schedule_id)
                    if saved_task.source_task_schedule_id else None
                ),
                "source_schedule_occurrence_id": (
                    str(saved_task.source_schedule_occurrence_id)
                    if saved_task.source_schedule_occurrence_id else None
                ),
            },
        )

        return saved_task



    def _get_active_assignments_for_task(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
    ):
        assignments = self.work_assignment_repository.list_by_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        return [
            assignment
            for assignment in assignments
            if assignment.removed_at is None
        ]


    def _ensure_all_active_assignments_completed(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
    ):
        active_assignments = self._get_active_assignments_for_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        if not active_assignments:
            raise ValueError(
                "Task must have at least one active assignment before completion"
            )

        unfinished_assignments = [
            assignment
            for assignment in active_assignments
            if assignment.status != WorkAssignmentStatus.COMPLETED
        ]

        if unfinished_assignments:
            raise ValueError(
                "All active assignments must be completed before task completion"
            )

        return active_assignments




    def create_task_from_schedule(
        self,
        *,
        schedule_id: UUID,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        scheduler_capability: SchedulerCapability,
    ) -> OperationalTaskRecord:
        """
        Create an operational task from a scheduled occurrence.

        Task details are derived from the persisted schedule.
        The caller cannot supply task details or creator identity.
        """

        # 1. Validate tenant identifiers.
        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        # 2. Retrieve the schedule within the specified tenant.
        schedule = self.task_schedule_service.get_schedule_for_runner(
            schedule_id=schedule_id,
            business_id=business_id,
            client_id=client_id,
            scheduler_capability=scheduler_capability,
        )

        # 3. Verify schedule ownership.
        if (
            schedule.business_id != business_id
            or schedule.client_id != client_id
        ):
            raise ValueError(
                "Schedule does not belong to the specified tenant"
            )

        # 4. Retrieve the occurrence within the same tenant.
        occurrence = self.occurrence_service.get_occurrence_for_runner(
            occurrence_id=occurrence_id,
            business_id=business_id,
            client_id=client_id,
            scheduler_capability=scheduler_capability,
        )

        # 5. Verify occurrence ownership.
        if (
            occurrence.business_id != business_id
            or occurrence.client_id != client_id
        ):
            raise ValueError(
                "Occurrence does not belong to the specified tenant"
            )

        if occurrence.schedule_id != schedule.schedule_id:
            raise ValueError(
                "Occurrence does not belong to the specified schedule"
            )

        # 6. Idempotency check.
        # If a task already exists for this occurrence, return it.
        existing_task = self.get_task_by_schedule_occurrence(
            source_schedule_occurrence_id=occurrence.occurrence_id,
            business_id=business_id,
            client_id=client_id
        )

        if existing_task is not None:
            return existing_task

        # 7. Only active schedules can generate new tasks.
        if not schedule.is_active:
            raise ValueError(
                "Inactive schedules cannot generate new tasks"
            )

        # 8. Only pending occurrences can generate new tasks.
        if occurrence.status.value != "pending":
            raise ValueError(
                "Only pending schedule occurrences can generate tasks"
            )

        # 9. Establish trusted system identity internally.
        system_actor_context = ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:task-schedule-service",
        )

        # 10. Construct and persist the task using the shared helper.
        return self._create_task_record(
            business_id=business_id,
            client_id=client_id,
            department_id=schedule.department_id,
            title=schedule.name,
            description=schedule.description,
            priority=schedule.priority,
            priority_source=TaskPrioritySource.SYSTEM,
            requires_verification=schedule.requires_verification,
            room_id=schedule.room_id,
            location_id=schedule.location_id,
            actor_context=system_actor_context,
            source_type=TaskSourceType.TASK_SCHEDULE,
            source_task_schedule_id=schedule.schedule_id,
            source_schedule_occurrence_id=occurrence.occurrence_id,
        )



    def create_task(
        self,
        *,
        business_id,
        client_id,
        department_id,
        title,
        actor_context: ActorContext,
        requires_verification,
        room_id=None,
        location_id=None,
        description=None,
        priority=TaskPriority.NORMAL,
        priority_source=TaskPrioritySource.SYSTEM,
        source_type=TaskSourceType.MANUAL,
        source_service_request_id=None,
        source_task_schedule_id=None,
        source_event_id=None,
        source_schedule_occurrence_id=None
    ):

        # 1. Validate tenant identifiers.
        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        # 2. Validate actor context.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 3. Validate source service request.
        #    Retrieve it once for authorization and source validation.
        source_request = None

        if source_type == TaskSourceType.SERVICE_REQUEST:

            if source_service_request_id is None:
                raise ValueError(
                    "Service request ID is required for this task source"
                )

            source_request = self.request_service.record_repository.get_by_id(
                source_service_request_id,
                business_id,
                client_id
            )

            if source_request is None:
                raise ValueError(
                    "Source service request does not exist within this tenant"
                )

            # Authorize creation from the service request.
            self.authorization_policy.authorize_service_request_task_creation(
                actor=actor_context,
                request=source_request
            )

        elif source_type == TaskSourceType.MANUAL:

            if source_service_request_id is not None:
                raise ValueError(
                    "Service request ID is only allowed for SERVICE_REQUEST tasks"
                )

            # Authorize manual task creation.
            self.authorization_policy.authorize_task_creation(
                actor=actor_context,
                permission=Permission.OPERATIONAL_TASK_CREATE,
                business_id=business_id,
                client_id=client_id
            )

        elif source_type in {
            TaskSourceType.SCHEDULE,
            TaskSourceType.EVENT,
            TaskSourceType.SCHEDULE_OCCURRENCE
        }:

            # Automatic creation is performed by trusted internal
            # scheduling/event workflows.
            #
            # Do not apply the manual task creation permission here.
            # The calling workflow must establish its own authority.

            pass

        else:
            raise ValueError("Unsupported task source")

        # 4. Validate source relationships.
        self._validate_source_service_request(
            source_type=source_type,
            source_service_request_id=source_service_request_id,
            business_id=business_id,
            client_id=client_id
        )

        self._validate_source_schedule_occurrence(
            source_type=source_type,
            source_task_schedule_id=source_task_schedule_id,
            source_schedule_occurrence_id=source_schedule_occurrence_id,
            business_id=business_id,
            client_id=client_id,
        )

        # 5. Validate physical target combination.
        return self._create_task_record(
            business_id=business_id,
            client_id=client_id,
            department_id=department_id,
            title=title,
            actor_context=actor_context,
            requires_verification=requires_verification,
            room_id=room_id,
            location_id=location_id,
            description=description,
            priority=priority,
            priority_source=priority_source,
            source_type=source_type,
            source_service_request_id=source_service_request_id,
            source_task_schedule_id=source_task_schedule_id,
            source_event_id=source_event_id,
            source_schedule_occurrence_id=source_schedule_occurrence_id,
        )


    def get_task(
        self,
        task_id,
        business_id,
        client_id
    ):
        """
        Retrieve an operational task within its tenant.
        """

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id
        )

        task = self.repository.get_by_id(
            task_id,
            business_id,
            client_id
        )

        if task is None:
            raise ValueError(
                "Operational task does not exist within this tenant"
            )

        return task



    # def list_tasks(
    #     self,
    #     business_id,
    #     client_id
    # ):
    #     """
    #     Retrieve all operational tasks belonging to a tenant.
    #     """

    #     business_id, client_id = self._validate_tenant_ids(
    #         business_id,
    #         client_id
    #     )

    #     return self.repository.list_by_tenant(
    #         business_id,
    #         client_id
    #     )

    def list_tasks(
        self,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
    ):
        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id,
        )

        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        allowed_department_id = (
            self.authorization_policy.authorize_task_collection(
                actor=actor_context,
                permission=Permission.OPERATIONAL_TASK_VIEW,
                business_id=business_id,
                client_id=client_id,
            )
        )

        # Read only after collection authorization succeeds.
        tasks = self.repository.list_by_tenant(
            business_id,
            client_id,
        )

        # Tenant members receive all tenant tasks.
        # Staff receive only their department's tasks.
        if allowed_department_id is not None:
            tasks = [
                task
                for task in tasks
                if task.department_id == allowed_department_id
            ]

        return sorted(
            tasks,
            key=lambda task: task.created_at,
            reverse=True,
        )


    def get_task_by_schedule_occurrence(
        self,
        source_schedule_occurrence_id,
        business_id,
        client_id,
    ):
        return self.repository.get_by_schedule_occurrence(
            source_schedule_occurrence_id=source_schedule_occurrence_id,
            business_id=business_id,
            client_id=client_id,
        )



    def start_task(
        self,
        *,
        task_id,
        business_id,
        client_id,
        actor_context: ActorContext
    ):
        """
        Transition an operational task from OPEN to IN_PROGRESS.
        """

        # 1. Retrieve the task within its tenant.

        task = self.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id
        )

        self.authorization_policy.authorize_task_action(
            actor = actor_context,
            permission = Permission.OPERATIONAL_TASK_START,
            task = task,
        )


        active_assignments = self._get_active_assignments_for_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        actor_has_started_assignment = any(
            assignment.staff_id == actor_context.staff_id
            and assignment.status == WorkAssignmentStatus.IN_PROGRESS
            for assignment in active_assignments
        )

        if not actor_has_started_assignment:
            raise ValueError(
                "Staff assignment must be started before starting the operational task"
            )

        # 2. Validate the current lifecycle state.

        if task.status != OperationalTaskStatus.OPEN:
            raise ValueError(
                "Only open tasks can be started"
            )

        # 3. Construct a fresh validated record.

        updated_task = OperationalTaskRecord.model_validate({
            **task.model_dump(),
            "status": OperationalTaskStatus.IN_PROGRESS,
            "updated_at": datetime.now(timezone.utc)
        })

        # 4. Persist the updated task.

        saved_task = self.repository.update(
            task,
            updated_task
        )

        # 5. Record the lifecycle transition.
        try:
            self._log_task_activity(
                task=saved_task,
                actor_context=actor_context,
                action="status_changed",
                description="Operational task started",
                changes={
                    "status": {
                        "old": task.status.value,
                        "new": saved_task.status.value,
                    }
                },
            )

        except Exception:
            self.repository.update(
                saved_task,
                task
            )
            raise

        return saved_task


    def complete_task(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        completion_note: str | None = None,
    ) -> OperationalTaskRecord:

        task = self.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        self.authorization_policy.authorize_task_action(
            actor=actor_context,
            permission=Permission.OPERATIONAL_TASK_COMPLETE,
            task=task,
        )

        self._ensure_all_active_assignments_completed(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        if task.status != OperationalTaskStatus.IN_PROGRESS:
            raise ValueError("Only in-progress tasks can be completed")

        if task.requires_verification:
            raise ValueError(
                "This task requires verification. "
                "Submit it for verification instead."
            )

        now = datetime.now(timezone.utc)

        updated_task = OperationalTaskRecord.model_validate({
            **task.model_dump(),
            "status": OperationalTaskStatus.COMPLETED,
            "completed_at": now,
            "completed_by_id": actor_context.actor_id,
            "completion_note": completion_note,
            "updated_at": now,
        })

        saved_task = self.repository.update(task, updated_task)

        try:
            self._log_task_activity(
                task=saved_task,
                actor_context=actor_context,
                action="status_changed",

                description="Operational task completed",
                changes={
                    "status": {
                        "old": task.status.value,
                        "new": saved_task.status.value,
                    }
                },
                metadata={
                    "completion_note": completion_note,
                },
            )

        except Exception:
            self.repository.update(
                saved_task,
                task
            )
            raise

        return saved_task



    def submit_for_verification(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        completion_note: str | None = None,
    ) -> OperationalTaskRecord:

        task = self.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        self.authorization_policy.authorize_task_action(
            actor = actor_context,
            permission = Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
            task = task,
        )

        self._ensure_all_active_assignments_completed(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        if task.status != OperationalTaskStatus.IN_PROGRESS:
            raise ValueError("Only in-progress tasks can be submitted for verification")

        if not task.requires_verification:
            raise ValueError("This task does not require verification")

        now = datetime.now(timezone.utc)

        updated_task = OperationalTaskRecord.model_validate({
            **task.model_dump(),
            "status": OperationalTaskStatus.AWAITING_VERIFICATION,
            "completed_at": now,
            "completed_by_id": actor_context.actor_id,
            "completion_note": completion_note,
            "updated_at": now,
        })

        saved_task = self.repository.update(task, updated_task)

        try:
            self._log_task_activity(
                task = saved_task,
                action="status_changed",
                actor_context=actor_context,
                description="Operational task submitted for verification",
                changes={
                    "status": {
                        "old": task.status.value,
                        "new": saved_task.status.value,
                    }
                },
                metadata={
                    "completion_note": completion_note,
                },
            )

        except Exception:
            self.repository.update(
                saved_task,
                task
            )
            raise

        return saved_task


    def verify_task(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        verification_note: str | None = None,
    ) -> OperationalTaskRecord:

        task = self.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        self.authorization_policy.authorize_task_action(
            actor = actor_context,
            permission = Permission.OPERATIONAL_TASK_VERIFY,
            task = task,
        )

        if task.status != OperationalTaskStatus.AWAITING_VERIFICATION:
            raise ValueError(
                "Only tasks awaiting verification can be verified"
            )

        now = datetime.now(timezone.utc)

        updated_task = OperationalTaskRecord.model_validate({
            **task.model_dump(),
            "status": OperationalTaskStatus.COMPLETED,
            "verified_at": now,
            "verified_by_id": actor_context.actor_id,
            "verification_note": verification_note,
            "updated_at": now,
        })

        saved_task = self.repository.update(task, updated_task)

        self._log_task_activity(
            task = saved_task,
            actor_context=actor_context,
            action="status_changed",
            description="Operational task verified and approved",
            changes={
                "status": {
                    "old": task.status.value,
                    "new": saved_task.status.value,
                }
            },
            metadata={
                "verification_note": verification_note,
                "completed_by_id": task.completed_by_id,
            },
        )

        return saved_task


    def reject_verification(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        reason: str,
    ) -> OperationalTaskRecord:

        task = self.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )


        self.authorization_policy.authorize_task_action(
            actor = actor_context,
            permission = Permission.OPERATIONAL_TASK_REJECT,
            task = task,
        )

        if task.status != OperationalTaskStatus.AWAITING_VERIFICATION:
            raise ValueError(
                "Only tasks awaiting verification can be rejected"
            )

        if not reason or not reason.strip():
            raise ValueError("Rejection reason is required")

        now = datetime.now(timezone.utc)

        updated_task = OperationalTaskRecord.model_validate({
            **task.model_dump(),
            "status": OperationalTaskStatus.IN_PROGRESS,

            "completed_at": None,
            "completed_by_id": None,
            "completion_note": None,

            "verified_at": None,
            "verified_by_id": None,
            "verification_note": None,

            "updated_at": now,
        })

        saved_task = self.repository.update(task, updated_task)

        self._log_task_activity(
            task = saved_task,
            actor_context=actor_context,
            action="verification_rejected",
            description="Operational task verification rejected",
            changes={
                "status": {
                    "old": task.status.value,
                    "new": saved_task.status.value,
                }
            },
            reason=reason.strip(),
            metadata={
                "completed_by_id": task.completed_by_id,
                "completion_note": task.completion_note,
            },
        )

        return saved_task




operational_task_repository = InMemoryOperationalTaskRepository()
