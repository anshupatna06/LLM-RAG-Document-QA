
from datetime import datetime, timezone
from typing import Callable

from agent.activity_logs import ActivityActorType
from agent.operational_tasks import TaskSourceType
from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.scheduler_capability import SchedulerCapability
from agent.task_schedule_occurrence_repository import DuplicateOccurrenceError

class TaskScheduleRunner:
    def __init__(
        self,
        task_schedule_service,
        occurrence_service,
        operational_task_service,
        scheduler_capability: SchedulerCapability,
        clock: Callable | None = None,
    ):
        self.task_schedule_service = task_schedule_service
        self.occurrence_service = occurrence_service
        self.operational_task_service = operational_task_service
        self._scheduler_capability=scheduler_capability
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        # self.system_actor_context = ActorContext(
        #     actor_type=ActivityActorType.SYSTEM,
        #     actor_id="system:task-schedule-runner",
        # )

    def _now(self) -> datetime:
        now = self.clock()

        if not isinstance(now, datetime):
            raise TypeError("clock must return a datetime")

        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Runner clock must return a timezone-aware datetime")

        return now.astimezone(timezone.utc)

    def run_due_schedules(
        self,
        *,
        business_id: str,
        client_id: str,
    ) -> dict:
        if not business_id or not business_id.strip():
            raise ValueError("business_id is required")

        if not client_id or not client_id.strip():
            raise ValueError("client_id is required")

        now = self._now()

        result = {
            "schedules_processed": 0,
            "occurrences_created": 0,
            "tasks_generated": 0,
            "occurrences_skipped": 0,
            "failures": 0,
        }

        schedules = self.task_schedule_service.list_active_schedules_for_runner(
            business_id=business_id,
            client_id=client_id,
            scheduler_capability=self._scheduler_capability,
        )

        for schedule in schedules:
            try:
                schedule_result = self._process_schedule(
                    schedule=schedule,
                    now=now,
                )

                if schedule_result["is_due"]:
                    result["schedules_processed"] += 1

                result["occurrences_created"] += (
                    schedule_result["occurrences_created"]
                )
                result["tasks_generated"] += (
                    schedule_result["tasks_generated"]
                )
                result["occurrences_skipped"] += (
                    schedule_result["occurrences_skipped"]
                )
                result["failures"] += schedule_result["failures"]

            except Exception as exc:
                # Isolate failures so one schedule cannot stop the others.
                print(
                    f"RUNNER ERROR: {type(exc).__name__}: {exc}"
                )
                result["failures"] += 1

        return result




    def run_all_due_schedules(self) -> dict:
        """
        Discover tenants with runnable schedules and process
        their due schedules independently.
        """

        # 1. Discover eligible tenant pairs using trusted access.
        tenant_pairs = (
            self.task_schedule_service.list_runnable_tenant_pairs_for_runner(
                scheduler_capability=self._scheduler_capability,
            )
        )

        # 2. Initialize aggregate results.
        result = {
            "tenants_discovered": len(tenant_pairs),
            "tenants_processed": 0,
            "schedules_processed": 0,
            "occurrences_created": 0,
            "tasks_generated": 0,
            "occurrences_skipped": 0,
            "failures": 0,
        }

        # 3. Process each tenant independently.
        for business_id, client_id in tenant_pairs:
            try:
                tenant_result = self.run_due_schedules(
                    business_id=business_id,
                    client_id=client_id,
                )

                result["tenants_processed"] += 1

                # 4. Aggregate the tenant's processing results.
                for key in (
                    "schedules_processed",
                    "occurrences_created",
                    "tasks_generated",
                    "occurrences_skipped",
                    "failures",
                ):
                    result[key] += tenant_result[key]

            except Exception as exc:
                # One tenant's unexpected failure must not
                # prevent other tenants from being processed.
                print(
                    "TENANT RUNNER ERROR: "
                    f"business_id={business_id}, "
                    f"client_id={client_id}, "
                    f"{type(exc).__name__}: {exc}"
                )
                result["failures"] += 1

        return result




    def _process_schedule(self, *, schedule, now: datetime) -> dict:
        due_run_times, next_run_at = (
            self.task_schedule_service.get_due_run_times(
                schedule=schedule,
                now=now,
            )
        )

        print(f"\nSCHEDULE: {schedule.schedule_id}")
        print(f"NEXT RUN AT: {schedule.next_run_at}")
        print(f"NOW: {now}")
        print(f"DUE RUN TIMES: {due_run_times}")
        print(f"NEXT CALCULATED RUN: {next_run_at}")

        outcome = {
            "is_due": bool(due_run_times),
            "occurrences_created": 0,
            "tasks_generated": 0,
            "occurrences_skipped": 0,
            "failures":0,
        }

        if not due_run_times:
            return outcome

        occurrences = []

        # Persist or retrieve every due occurrence before generating a task.
        for scheduled_for in due_run_times:
            print(f"CREATING/RETRIEVING OCCURRENCE: {scheduled_for}")
            occurrence, was_created = self._get_or_create_occurrence(
                schedule=schedule,
                scheduled_for=scheduled_for,
            )

            print(f"OCCURRENCE: {occurrence}")
            print(f"WAS CREATED: {was_created}")


            occurrences.append(occurrence)

            if was_created:
                outcome["occurrences_created"] += 1

        # Debugging
        print("TOTAL OCCURRENCES:", len(occurrences))
        print("LATEST OCCURRENCE:", occurrences[-1].scheduled_for)
        print("LATEST STATUS:", occurrences[-1].status)


        latest_occurrence = occurrences[-1]

        # Only the latest due PENDING occurrence can generate a task.
        if latest_occurrence.status.value == "pending":
            generated, failed = self._process_latest_occurrence(
                schedule=schedule,
                occurrence=latest_occurrence,
            )
            print("LATEST OCCURRENCE RESULT:", generated, failed)

            if generated:
                outcome["tasks_generated"] += 1

            if failed:
                outcome["failures"] += 1

        # Older pending executions are superseded by the latest due one.
        for occurrence in occurrences[:-1]:
            print("PROCESSING OLDER OCCURRENCE:", occurrence.scheduled_for)
            if occurrence.status.value != "pending":
                continue

            self.occurrence_service.mark_as_skipped(
                occurrence_id=occurrence.occurrence_id,
                business_id=schedule.business_id,
                client_id=schedule.client_id,
                skip_reason=(
                    "Superseded by a newer scheduled occurrence "
                    "during recovery."
                ),
                scheduler_capability=self._scheduler_capability,
            )

            outcome["occurrences_skipped"] += 1

        # Advance only after occurrence outcomes have been safely persisted.
        self.task_schedule_service.advance_schedule(
            schedule_id=schedule.schedule_id,
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            next_run_at=next_run_at,
            scheduler_capability=self._scheduler_capability,
        )
        print("DUE RUN TIMES:", due_run_times)
        print("CALCULATED NEXT RUN:", next_run_at)

        return outcome

    def _get_or_create_occurrence(
        self,
        *,
        schedule,
        scheduled_for: datetime,
    ):
        try:
            occurrence = self.occurrence_service.create_occurrence(
                business_id=schedule.business_id,
                client_id=schedule.client_id,
                schedule_id=schedule.schedule_id,
                scheduled_for=scheduled_for,
                scheduler_capability=self._scheduler_capability,
            )
            return occurrence, True

        except DuplicateOccurrenceError:
            # A duplicate occurrence may already exist from an earlier run.
            occurrence = (
                self.occurrence_service.get_occurrence_by_schedule_and_time(
                    schedule_id=schedule.schedule_id,
                    scheduled_for=scheduled_for,
                    business_id=schedule.business_id,
                    client_id=schedule.client_id,
                    scheduler_capability=self._scheduler_capability,
                )
            )

            if occurrence is None:
                raise

            return occurrence, False

    def _process_latest_occurrence(
        self,
        *,
        schedule,
        occurrence,
    ) -> tuple[bool, bool]:
        existing_task = (
            self.operational_task_service.get_task_by_schedule_occurrence(
                source_schedule_occurrence_id=occurrence.occurrence_id,
                business_id=schedule.business_id,
                client_id=schedule.client_id,
            )
        )
        print("PROCESSING LATEST OCCURRENCE")

        if existing_task is not None:
            # Recover from a crash after task creation but before
            # the occurrence was marked GENERATED.
            self.occurrence_service.mark_as_generated(
                occurrence_id=occurrence.occurrence_id,
                business_id=schedule.business_id,
                client_id=schedule.client_id,
                task_id=existing_task.task_id,
                scheduler_capability=self._scheduler_capability,
            )
            return False, False

        try:
            task = self._generate_task(
                schedule=schedule,
                occurrence=occurrence,
            )

        except Exception as exc:
            # Only task-generation failures should mark the occurrence FAILED.
            self.occurrence_service.mark_as_failed(
                occurrence_id=occurrence.occurrence_id,
                business_id=schedule.business_id,
                client_id=schedule.client_id,
                failure_reason=str(exc) or "Task generation failed",
                scheduler_capability=self._scheduler_capability,
            )
            return False, True

        # Keep this outside the task-generation try/except.
        # If this update fails, the task already exists and must not be
        # incorrectly recorded as a failed generation.
        self.occurrence_service.mark_as_generated(
            occurrence_id=occurrence.occurrence_id,
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            task_id=task.task_id,
            scheduler_capability=self._scheduler_capability,
        )
        

        return True, False


    def _generate_task(self, *, schedule, occurrence):
        return self.operational_task_service.create_task_from_schedule(
            schedule_id=schedule.schedule_id,
            occurrence_id=occurrence.occurrence_id,
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            scheduler_capability=self._scheduler_capability,
        )

    # def _generate_task(self, *, schedule, occurrence):
    #     return self.operational_task_service.create_task(
    #         business_id=schedule.business_id,
    #         client_id=schedule.client_id,
    #         department_id=schedule.department_id,
    #         title=schedule.name,
    #         description=schedule.description,
    #         priority=schedule.priority,
    #         requires_verification=schedule.requires_verification,
    #         actor_context=self.system_actor_context,
    #         source_type=TaskSourceType.TASK_SCHEDULE,
    #         source_task_schedule_id=schedule.schedule_id,
    #         source_schedule_occurrence_id=occurrence.occurrence_id,
    #         room_id=schedule.room_id,
    #         location_id=schedule.location_id,
    #     )
