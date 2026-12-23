
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID

from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)
from agent.permissions import Permission

from agent.task_schedule_occurrence_authorization_policy import (
    TaskScheduleOccurrenceAuthorizationPolicy,
)

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.scheduler_capability import SchedulerCapability


class TaskScheduleOccurrenceService:

    def __init__(
        self,
        repository,
        activity_log_service,
        scheduler_capability: SchedulerCapability,
        authorization_policy: TaskScheduleOccurrenceAuthorizationPolicy,
        clock: Callable | None = None,
    ):
        self.repository = repository
        self.activity_log_service=activity_log_service
        self.authorization_policy=authorization_policy
        self.clock = clock or (
            lambda: datetime.now(timezone.utc)
        )
        self._scheduler_capability=scheduler_capability

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _now(self) -> datetime:
        now = self.clock()

        if not isinstance(now, datetime):
            raise TypeError("Clock must return a datetime")

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Clock must return a timezone-aware datetime")

        return now.astimezone(timezone.utc)


    def _get_system_actor_context(self) -> ActorContext:
        return ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:task-schedule-runner",
        )


    def _log_occurrence_activity(
        self,
        *,
        occurrence: TaskScheduleOccurrenceRecord,
        actor_context: ActorContext,
        action: str,
        description: str,
        changes: dict | None = None,
        reason: str | None = None,
    ):
        self.activity_log_service.log_activity(
            business_id=occurrence.business_id,
            client_id=occurrence.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action=action,
            category=ActivityCategory.TASK_SCHEDULE,
            entity_type="task_schedule_occurrence",
            entity_id=str(occurrence.occurrence_id),
            description=description,
            changes=changes,
            reason=reason,
            metadata={
                "schedule_id": str(occurrence.schedule_id),
                "occurrence_id": str(occurrence.occurrence_id),
                "scheduled_for": occurrence.scheduled_for.isoformat(),
            },
        )

    def _get_existing_occurrence(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
    ) -> TaskScheduleOccurrenceRecord:

        occurrence = self.repository.get_by_id(
            occurrence_id,
            business_id,
            client_id,
        )

        if occurrence is None:
            raise ValueError(
                "Occurrence does not exist within this tenant"
            )

        return occurrence

    def _update_occurrence(
        self,
        occurrence: TaskScheduleOccurrenceRecord,
        **changes,
    ) -> TaskScheduleOccurrenceRecord:

        updated_data = occurrence.model_dump()
        updated_data.update(changes)
        updated_data["updated_at"] = self._now()

        updated_occurrence = TaskScheduleOccurrenceRecord(
            **updated_data
        )

        return self.repository.update(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            updated_occurrence,
        )

    def _validate_reason(
        self,
        reason: str,
        field_name: str,
    ) -> str:

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"{field_name} cannot be empty"
            )

        return reason.strip()




    def _validate_scheduler_capability(
        self,
        scheduler_capability: SchedulerCapability,
    ) -> None:

        if (
            not isinstance(scheduler_capability, SchedulerCapability)
            or scheduler_capability is not self._scheduler_capability
        ):
            raise PermissionError(
                "Unauthorized scheduler operation"
            )

    # --------------------------------------------------
    # Create
    # --------------------------------------------------

    def create_occurrence(
        self,
        *,
        business_id: str,
        client_id: str,
        schedule_id: UUID,
        scheduled_for: datetime,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord:


        self._validate_scheduler_capability(scheduler_capability)

        actor_context = self._get_system_actor_context()

        now = self._now()

        occurrence = TaskScheduleOccurrenceRecord(
            business_id=business_id,
            client_id=client_id,
            schedule_id=schedule_id,
            scheduled_for=scheduled_for,
            status=TaskScheduleOccurrenceStatus.PENDING,
            attempt_count=0,
            created_at=now,
            updated_at=now,
        )

        occurrence = self.repository.add(occurrence)

        self._log_occurrence_activity(
            occurrence=occurrence,
            actor_context=actor_context,
            action="created",
            description="Task schedule occurrence created",
        )

        return occurrence

    # --------------------------------------------------
    # Retrieve
    # --------------------------------------------------

    def get_occurrence(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext,
    ) -> TaskScheduleOccurrenceRecord:

        self.authorization_policy.authorize_occurrence_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id=business_id,
            client_id=client_id,
            target_occurrence_id=occurrence_id,
        )


        return self._get_existing_occurrence(
            occurrence_id,
            business_id,
            client_id,
        )



    def get_occurrence_for_runner(
        self,
        *,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord:

        self._validate_scheduler_capability(scheduler_capability)

        if not isinstance(business_id, str) or not business_id.strip():
            raise ValueError("business_id cannot be empty")

        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id cannot be empty")

        return self._get_existing_occurrence(
            occurrence_id,
            business_id.strip(),
            client_id.strip(),
        )



    def get_occurrence_by_schedule_and_time(
        self,
        schedule_id: UUID,
        scheduled_for: datetime,
        business_id: str,
        client_id: str,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord | None:

        self._validate_scheduler_capability(scheduler_capability)

        return self.repository.get_by_schedule_and_time(
            schedule_id,
            scheduled_for,
            business_id,
            client_id,
        )

    # --------------------------------------------------
    # List
    # --------------------------------------------------

    def list_occurrences(
        self,
        *,
        business_id: str,
        actor_context:ActorContext,
        client_id: str,
        schedule_id: UUID | None = None,
        status: TaskScheduleOccurrenceStatus | None = None,
    ) -> list[TaskScheduleOccurrenceRecord]:

        self.authorization_policy.authorize_occurrence_collection(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )


        occurrences = self.repository.list_by_tenant(
            business_id,
            client_id,
        )

        if schedule_id is not None:
            occurrences = [
                occurrence
                for occurrence in occurrences
                if occurrence.schedule_id == schedule_id
            ]

        if status is not None:
            occurrences = [
                occurrence
                for occurrence in occurrences
                if occurrence.status == status
            ]

        return occurrences

    # --------------------------------------------------
    # Mark as generated
    # --------------------------------------------------

    def mark_as_generated(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        task_id: UUID,
        *,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord:

        self._validate_scheduler_capability(scheduler_capability)


        actor_context = self._get_system_actor_context()

        occurrence = self._get_existing_occurrence(
            occurrence_id,
            business_id,
            client_id,
        )

        if occurrence.status != TaskScheduleOccurrenceStatus.PENDING:
            raise ValueError(
                "Only pending occurrences can be marked as generated"
            )

        if not isinstance(task_id, UUID):
            raise ValueError("task_id must be a UUID")

        now = self._now()

        updated_occurrence=self._update_occurrence(
            occurrence,
            status=TaskScheduleOccurrenceStatus.GENERATED,
            task_id=task_id,
            attempt_count=occurrence.attempt_count + 1,
            last_attempt_at=now,
            generated_at=now,
            failure_reason=None,
            skip_reason=None,
        )

        self._log_occurrence_activity(
            occurrence=updated_occurrence,
            actor_context=actor_context,
            action="generated",
            description="Operational task generated from schedule occurrence",
            changes={
                "status": {
                    "old": occurrence.status.value,
                    "new": updated_occurrence.status.value,
                },
                "task_id": {
                    "old": None,
                    "new": str(task_id),
                },
            },
        )

        return updated_occurrence

    # --------------------------------------------------
    # Mark as failed
    # --------------------------------------------------

    def mark_as_failed(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        failure_reason: str,
        *,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord:

        self._validate_scheduler_capability(scheduler_capability)

        actor_context = self._get_system_actor_context()

        failure_reason = self._validate_reason(
            failure_reason,
            "failure_reason",
        )

        occurrence = self._get_existing_occurrence(
            occurrence_id,
            business_id,
            client_id,
        )

        if occurrence.status != TaskScheduleOccurrenceStatus.PENDING:
            raise ValueError(
                "Only pending occurrences can be marked as failed"
            )

        now = self._now()

        failed_occurrence=self._update_occurrence(
            occurrence,
            status=TaskScheduleOccurrenceStatus.FAILED,
            attempt_count=occurrence.attempt_count + 1,
            last_attempt_at=now,
            failure_reason=failure_reason,
            task_id=None,
            generated_at=None,
            skip_reason=None,
        )

        self._log_occurrence_activity(
            occurrence=failed_occurrence,
            actor_context=actor_context,
            action="failed",
            description="Task schedule occurrence generation failed",
            changes={
                "status": {
                    "old": occurrence.status.value,
                    "new": failed_occurrence.status.value,
                },
                "failure_reason": {
                    "old": occurrence.failure_reason,
                    "new": failure_reason,
                },
            },
            reason=failure_reason,
        )

        return failed_occurrence

    # --------------------------------------------------
    # Retry
    # --------------------------------------------------

    def retry_occurrence(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context:ActorContext,
    ) -> TaskScheduleOccurrenceRecord:


        self.authorization_policy.authorize_occurrence_action(
            actor=actor_context,
            permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
            business_id=business_id,
            client_id=client_id,
            target_occurrence_id=occurrence_id,
        )

        occurrence = self._get_existing_occurrence(
            occurrence_id,
            business_id,
            client_id,
        )

        if occurrence.status != TaskScheduleOccurrenceStatus.FAILED:
            raise ValueError(
                "Only failed occurrences can be retried"
            )

        retried_occurrence=self._update_occurrence(
            occurrence,
            status=TaskScheduleOccurrenceStatus.PENDING,
            task_id=None,
            generated_at=None,
            failure_reason=None,
            skip_reason=None,
        )

        self._log_occurrence_activity(
            occurrence=retried_occurrence,
            actor_context=actor_context,
            action="retried",
            description="Task schedule occurrence retry initiated",
            changes={
                "status": {
                    "old": occurrence.status.value,
                    "new": retried_occurrence.status.value,
                },
                "failure_reason": {
                    "old": occurrence.failure_reason,
                    "new": None,
                },
            },
        )

        return retried_occurrence

    # --------------------------------------------------
    # Mark as skipped
    # --------------------------------------------------

    def mark_as_skipped(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        skip_reason: str,
        *,
        scheduler_capability: SchedulerCapability,
    ) -> TaskScheduleOccurrenceRecord:

        self._validate_scheduler_capability(scheduler_capability)

        system_actor_context = ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:task-schedule-runner",
        )

        skip_reason = self._validate_reason(
            skip_reason,
            "skip_reason",
        )

        occurrence = self._get_existing_occurrence(
            occurrence_id,
            business_id,
            client_id,
        )

        if occurrence.status != TaskScheduleOccurrenceStatus.PENDING:
            raise ValueError(
                "Only pending occurrences can be skipped"
            )

        updated_occurrence=self._update_occurrence(
            occurrence,
            status=TaskScheduleOccurrenceStatus.SKIPPED,
            task_id=None,
            generated_at=None,
            skip_reason=skip_reason,
            failure_reason=None,
        )

        self._log_occurrence_activity(
            occurrence=updated_occurrence,
            actor_context=system_actor_context,
            action="skipped",
            description="Task schedule occurrence skipped",
            changes={
                "status": {
                    "old": occurrence.status.value,
                    "new": updated_occurrence.status.value,
                },
                "skip_reason": {
                    "old": occurrence.skip_reason,
                    "new": skip_reason,
                },
            },
            reason=skip_reason,
        )

        return updated_occurrence
