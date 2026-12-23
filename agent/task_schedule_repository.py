from uuid import UUID

from agent.task_schedules import TaskScheduleRecord


class InMemoryTaskScheduleRepository:

    def __init__(self):
        self._records: dict[UUID, TaskScheduleRecord] = {}

    def add(self, schedule: TaskScheduleRecord) -> TaskScheduleRecord:
        if not isinstance(schedule, TaskScheduleRecord):
            raise TypeError("schedule must be a TaskScheduleRecord")

        if schedule.schedule_id in self._records:
            raise ValueError("Task schedule already exists")

        self._records[schedule.schedule_id] = schedule
        return schedule

    def get_by_id(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
    ) -> TaskScheduleRecord | None:

        schedule = self._records.get(schedule_id)

        if schedule is None:
            return None

        if (
            schedule.business_id != business_id
            or schedule.client_id != client_id
        ):
            return None

        return schedule

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str,
    ) -> list[TaskScheduleRecord]:

        return [
            schedule
            for schedule in self._records.values()
            if (
                schedule.business_id == business_id
                and schedule.client_id == client_id
            )
        ]

    def list_active_by_tenant(
        self,
        business_id: str,
        client_id: str,
    ) -> list[TaskScheduleRecord]:

        return [
            schedule
            for schedule in self._records.values()
            if (
                schedule.business_id == business_id
                and schedule.client_id == client_id
                and schedule.is_active
            )
        ]




    def list_runnable_tenant_pairs(self) -> list[tuple[str, str]]:
        """
        Return unique tenant pairs that have active schedules
        with a scheduled next execution.
        """

        tenant_pairs = {
            (schedule.business_id, schedule.client_id)
            for schedule in self._records.values()
            if (
                schedule.is_active
                and schedule.next_run_at is not None
            )
        }

        return sorted(tenant_pairs)

    

    def update(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
        updated_schedule: TaskScheduleRecord,
    ) -> TaskScheduleRecord:

        if not isinstance(updated_schedule, TaskScheduleRecord):
            raise TypeError("updated_schedule must be a TaskScheduleRecord")

        existing = self.get_by_id(
            schedule_id,
            business_id,
            client_id,
        )

        if existing is None:
            raise ValueError("Task schedule does not exist within this tenant")

        immutable_fields = (
            "schedule_id",
            "business_id",
            "client_id",
            "created_at",
        )

        for field in immutable_fields:
            if getattr(existing, field) != getattr(updated_schedule, field):
                raise ValueError(f"{field} cannot be modified")

        self._records[schedule_id] = updated_schedule

        return updated_schedule