
from datetime import date, datetime, time, timezone
from enum import Enum
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from agent.operational_tasks import TaskPriority


class ScheduleFrequency(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    CUSTOM_INTERVAL = "custom_interval"


class Weekday(str, Enum):
    MONDAY = "monday"
    TUESDAY = "tuesday"
    WEDNESDAY = "wednesday"
    THURSDAY = "thursday"
    FRIDAY = "friday"
    SATURDAY = "saturday"
    SUNDAY = "sunday"


class TaskScheduleRecord(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    schedule_id: UUID = Field(default_factory=uuid4)

    business_id: str
    client_id: str

    name: str
    description: str | None = None

    department_id: UUID
    room_id: UUID | None = None
    location_id: UUID | None = None

    priority: TaskPriority = TaskPriority.NORMAL
    requires_verification: StrictBool = False

    frequency: ScheduleFrequency

    # Recurrence-specific configuration.
    interval_value: int | None = None
    days_of_week: tuple[Weekday, ...] = ()
    day_of_month: int | None = None

    # Local execution time and timezone.
    run_at: time
    timezone: str

    # Schedule validity window.
    start_date: date
    end_date: date | None = None

    # Calculated by the service in UTC.
    next_run_at: datetime | None

    is_active: StrictBool = True

    created_by_id: str

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator(
        "business_id",
        "client_id",
        "name",
        "created_by_id",
    )
    @classmethod
    def validate_required_strings(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Field cannot be empty")

        return value

    @field_validator("description")
    @classmethod
    def normalize_description(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()
        return value or None

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("timezone cannot be empty")

        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Invalid IANA timezone")

        return value

    @field_validator("run_at")
    @classmethod
    def validate_run_at(cls, value: time) -> time:
        if value.tzinfo is not None:
            raise ValueError(
                "run_at must be a local time without timezone information"
            )

        return value

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_aware_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware")

        return value.astimezone(timezone.utc)


    @field_validator("next_run_at")
    @classmethod
    def validate_next_run_at(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return None

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("next_run_at must be timezone-aware")

        return value.astimezone(timezone.utc)

    @field_validator("interval_value")
    @classmethod
    def validate_interval_value(
        cls,
        value: int | None,
    ) -> int | None:
        if value is not None and value < 1:
            raise ValueError("interval_value must be at least 1")

        return value

    @field_validator("day_of_month")
    @classmethod
    def validate_day_of_month(
        cls,
        value: int | None,
    ) -> int | None:
        if value is not None and not 1 <= value <= 31:
            raise ValueError("day_of_month must be between 1 and 31")

        return value

    @model_validator(mode="before")
    @classmethod
    def initialize_shared_timestamps(cls, data):
        if not isinstance(data, dict):
            return data

        data = data.copy()

        now = datetime.now(timezone.utc)

        if "created_at" not in data:
            data["created_at"] = now

        if "updated_at" not in data:
            data["updated_at"] = data["created_at"]

        return data

    @model_validator(mode="after")
    def validate_schedule(self):
        # Room and location cannot both be specified.
        if self.room_id is not None and self.location_id is not None:
            raise ValueError(
                "A schedule cannot target both a room and a location"
            )

        # Date range validation.
        if (
            self.end_date is not None
            and self.end_date < self.start_date
        ):
            raise ValueError(
                "end_date cannot be earlier than start_date"
            )

        # Timestamp ordering.
        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        # Recurrence-specific validation.
        if self.frequency == ScheduleFrequency.DAILY:
            if self.interval_value is not None:
                raise ValueError(
                    "DAILY schedules cannot define interval_value"
                )

            if self.days_of_week or self.day_of_month is not None:
                raise ValueError(
                    "DAILY schedules cannot define weekday or monthly rules"
                )

        elif self.frequency == ScheduleFrequency.WEEKLY:
            if not self.days_of_week:
                raise ValueError(
                    "WEEKLY schedules require at least one weekday"
                )

            if len(set(self.days_of_week)) != len(self.days_of_week):
                raise ValueError(
                    "days_of_week cannot contain duplicates"
                )

            if (
                self.interval_value is not None
                or self.day_of_month is not None
            ):
                raise ValueError(
                    "WEEKLY schedules cannot define interval_value "
                    "or day_of_month"
                )

        elif self.frequency == ScheduleFrequency.MONTHLY:
            if self.day_of_month is None:
                raise ValueError(
                    "MONTHLY schedules require day_of_month"
                )

            if self.interval_value is not None or self.days_of_week:
                raise ValueError(
                    "MONTHLY schedules cannot define interval_value "
                    "or days_of_week"
                )

        elif self.frequency == ScheduleFrequency.CUSTOM_INTERVAL:
            if self.interval_value is None:
                raise ValueError(
                    "CUSTOM_INTERVAL schedules require interval_value"
                )

            if self.days_of_week or self.day_of_month is not None:
                raise ValueError(
                    "CUSTOM_INTERVAL schedules cannot define "
                    "weekday or monthly rules"
                )

        return self
