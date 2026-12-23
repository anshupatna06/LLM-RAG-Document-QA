from uuid import UUID

from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)

class DuplicateOccurrenceError(Exception):
    pass

class InMemoryTaskScheduleOccurrenceRepository:

    def __init__(self):
        self._records: dict[
            UUID, TaskScheduleOccurrenceRecord
        ] = {}

    def add(
        self,
        occurrence: TaskScheduleOccurrenceRecord,
    ) -> TaskScheduleOccurrenceRecord:

        if not isinstance(occurrence, TaskScheduleOccurrenceRecord):
            raise TypeError(
                "occurrence must be a TaskScheduleOccurrenceRecord"
            )

        

        # Prevent duplicate scheduled executions within a tenant.
        for existing in self._records.values():

            if (
                existing.business_id == occurrence.business_id
                and existing.client_id == occurrence.client_id
                and existing.schedule_id == occurrence.schedule_id
                and existing.scheduled_for == occurrence.scheduled_for
            ):
                raise DuplicateOccurrenceError(
                    "Occurrence already exists for this scheduled execution"
                )
        self._records[occurrence.occurrence_id] = occurrence

        return occurrence

    def get_by_id(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
    ) -> TaskScheduleOccurrenceRecord | None:

        occurrence = self._records.get(occurrence_id)

        if occurrence is None:
            return None

        if (
            occurrence.business_id != business_id
            or occurrence.client_id != client_id
        ):
            return None

        return occurrence

    def get_by_schedule_and_time(
        self,
        schedule_id: UUID,
        scheduled_for,
        business_id: str,
        client_id: str,
    ) -> TaskScheduleOccurrenceRecord | None:

        for occurrence in self._records.values():

            if (
                occurrence.schedule_id == schedule_id
                and occurrence.scheduled_for == scheduled_for
                and occurrence.business_id == business_id
                and occurrence.client_id == client_id
            ):
                return occurrence

        return None

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str,
    ) -> list[TaskScheduleOccurrenceRecord]:

        return [
            occurrence
            for occurrence in self._records.values()
            if (
                occurrence.business_id == business_id
                and occurrence.client_id == client_id
            )
        ]

    def list_by_schedule(
        self,
        schedule_id: UUID,
        business_id: str,
        client_id: str,
    ) -> list[TaskScheduleOccurrenceRecord]:

        return [
            occurrence
            for occurrence in self._records.values()
            if (
                occurrence.schedule_id == schedule_id
                and occurrence.business_id == business_id
                and occurrence.client_id == client_id
            )
        ]

    def list_by_status(
        self,
        status: TaskScheduleOccurrenceStatus,
        business_id: str,
        client_id: str,
    ) -> list[TaskScheduleOccurrenceRecord]:

        return [
            occurrence
            for occurrence in self._records.values()
            if (
                occurrence.status == status
                and occurrence.business_id == business_id
                and occurrence.client_id == client_id
            )
        ]

    def update(
        self,
        occurrence_id: UUID,
        business_id: str,
        client_id: str,
        updated_occurrence: TaskScheduleOccurrenceRecord,
    ) -> TaskScheduleOccurrenceRecord:

        if not isinstance(
            updated_occurrence,
            TaskScheduleOccurrenceRecord,
        ):
            raise TypeError(
                "updated_occurrence must be a TaskScheduleOccurrenceRecord"
            )

        existing = self.get_by_id(
            occurrence_id,
            business_id,
            client_id,
        )

        if existing is None:
            raise ValueError(
                "Occurrence does not exist within this tenant"
            )

        immutable_fields = (
            "occurrence_id",
            "business_id",
            "client_id",
            "schedule_id",
            "scheduled_for",
            "created_at",
        )

        for field in immutable_fields:

            if (
                getattr(existing, field)
                != getattr(updated_occurrence, field)
            ):
                raise ValueError(
                    f"{field} cannot be modified"
                )

        self._records[occurrence_id] = updated_occurrence

        return updated_occurrence