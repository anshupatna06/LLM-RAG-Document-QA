from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)


class TaskScheduleOccurrenceStatus(str, Enum):
    PENDING = "pending"
    GENERATED = "generated"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskScheduleOccurrenceRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    occurrence_id: UUID = Field(default_factory=uuid4)

    business_id: str
    client_id: str

    schedule_id: UUID
    scheduled_for: datetime

    status: TaskScheduleOccurrenceStatus = (
        TaskScheduleOccurrenceStatus.PENDING
    )

    task_id: UUID | None = None

    attempt_count: StrictInt = 0
    last_attempt_at: datetime | None = None

    generated_at: datetime | None = None

    failure_reason: str | None = None
    skip_reason: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator(
        "business_id",
        "client_id",
    )
    @classmethod
    def validate_required_strings(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty")

        return value

    @field_validator(
        "failure_reason",
        "skip_reason",
    )
    @classmethod
    def normalize_optional_reasons(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        value = value.strip()

        return value or None

    @field_validator(
        "scheduled_for",
        "last_attempt_at",
        "generated_at",
        "created_at",
        "updated_at",
    )
    @classmethod
    def validate_aware_datetime(
        cls,
        value: datetime | None,
    ) -> datetime | None:

        if value is None:
            return None

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware")

        return value.astimezone(timezone.utc)

    @model_validator(mode="before")
    @classmethod
    def initialize_timestamps(cls, data):

        if not isinstance(data, dict):
            return data

        data = data.copy()

        now = datetime.now(timezone.utc)

        if data.get("created_at") is None:
            data["created_at"] = now

        if data.get("updated_at") is None:
            data["updated_at"] = data["created_at"]

        return data

    @model_validator(mode="after")
    def validate_occurrence(self):

        if self.attempt_count < 0:
            raise ValueError("attempt_count cannot be negative")

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        if self.last_attempt_at is not None:
            if self.last_attempt_at < self.created_at:
                raise ValueError(
                    "last_attempt_at cannot be earlier than created_at"
                )

        if self.generated_at is not None:
            if self.generated_at < self.created_at:
                raise ValueError(
                    "generated_at cannot be earlier than created_at"
                )

        if self.status == TaskScheduleOccurrenceStatus.PENDING:

            if self.task_id is not None or self.generated_at is not None:
                raise ValueError(
                    "Pending occurrence cannot have a generated task"
                )

            if self.failure_reason is None and self.skip_reason is not None:
                raise ValueError(
                    "Pending occurrence cannot have a skip reason"
                )

        elif self.status == TaskScheduleOccurrenceStatus.GENERATED:

            if self.task_id is None:
                raise ValueError(
                    "Generated occurrence must reference an operational task"
                )

            if self.generated_at is None:
                raise ValueError(
                    "Generated occurrence must have generated_at"
                )

            if self.last_attempt_at is None or self.attempt_count < 1:
                raise ValueError(
                    "Generated occurrence must have a recorded attempt"
                )

            if self.failure_reason is not None or self.skip_reason is not None:
                raise ValueError(
                    "Generated occurrence cannot have failure or skip reasons"
                )

        elif self.status == TaskScheduleOccurrenceStatus.FAILED:

            if self.task_id is not None or self.generated_at is not None:
                raise ValueError(
                    "Failed occurrence cannot reference a generated task"
                )

            if self.attempt_count < 1 or self.last_attempt_at is None:
                raise ValueError(
                    "Failed occurrence must have a recorded attempt"
                )

            if self.failure_reason is None:
                raise ValueError(
                    "Failed occurrence must have a failure reason"
                )

        elif self.status == TaskScheduleOccurrenceStatus.SKIPPED:

            if self.task_id is not None or self.generated_at is not None:
                raise ValueError(
                    "Skipped occurrence cannot reference a generated task"
                )

            if self.skip_reason is None:
                raise ValueError(
                    "Skipped occurrence must have a skip reason"
                )

        return self