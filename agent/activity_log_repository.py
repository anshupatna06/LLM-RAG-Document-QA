
from typing import Optional
from uuid import UUID

from agent.activity_logs import ActivityLogRecord


class InMemoryActivityLogRepository:

    def __init__(
        self,
        records: Optional[list[ActivityLogRecord]] = None
    ):
        # Use the supplied storage or create fresh storage.
        self._records = records if records is not None else []

    # --------------------------------------------------
    # Add activity
    # --------------------------------------------------

    def add(self, activity: ActivityLogRecord):

        if not isinstance(activity, ActivityLogRecord):
            raise TypeError(
                "Only ActivityLogRecord instances can be stored"
            )

        # Prevent duplicate activity IDs.
        existing = self.get_by_id_unscoped(
            activity.activity_id
        )

        if existing is not None:
            raise ValueError(
                f"Activity with ID {activity.activity_id} already exists"
            )

        self._records.append(activity)

        return activity

    # --------------------------------------------------
    # Internal lookup by globally unique activity ID
    # --------------------------------------------------

    def get_by_id_unscoped(
        self,
        activity_id: UUID
    ) -> Optional[ActivityLogRecord]:

        for record in self._records:

            if record.activity_id == activity_id:
                return record

        return None

    # --------------------------------------------------
    # Tenant-scoped lookup
    # --------------------------------------------------

    def get_by_id(
        self,
        activity_id: UUID,
        business_id: str,
        client_id: str
    ) -> Optional[ActivityLogRecord]:

        for record in self._records:

            if (
                record.activity_id == activity_id
                and record.business_id == business_id
                and record.client_id == client_id
            ):
                return record

        return None

    # --------------------------------------------------
    # List activities by tenant
    # --------------------------------------------------

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str
    ) -> list[ActivityLogRecord]:

        records = [
            record
            for record in self._records
            if (
                record.business_id == business_id
                and record.client_id == client_id
            )
        ]

        return self._sort_records(records)

    # --------------------------------------------------
    # List activities by affected entity
    # --------------------------------------------------

    def list_by_entity(
        self,
        business_id: str,
        client_id: str,
        entity_type: str,
        entity_id: str
    ) -> list[ActivityLogRecord]:

        records = [
            record
            for record in self._records
            if (
                record.business_id == business_id
                and record.client_id == client_id
                and record.entity_type == entity_type
                and record.entity_id == entity_id
            )
        ]

        return self._sort_records(records)

    # --------------------------------------------------
    # List activities by correlation ID
    # --------------------------------------------------

    def list_by_correlation_id(
        self,
        business_id: str,
        client_id: str,
        correlation_id: UUID
    ) -> list[ActivityLogRecord]:

        records = [
            record
            for record in self._records
            if (
                record.business_id == business_id
                and record.client_id == client_id
                and record.correlation_id == correlation_id
            )
        ]

        return self._sort_records(records)

    # --------------------------------------------------
    # Internal chronological sorting
    # --------------------------------------------------

    @staticmethod
    def _sort_records(
        records: list[ActivityLogRecord]
    ) -> list[ActivityLogRecord]:

        return sorted(
            records,
            key=lambda record: (
                record.occurred_at,
                str(record.activity_id)
            )
        )
