
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


from enum import Enum


class WorkAssignmentStatus(str, Enum):
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"

class WorkAssignmentRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # Identity
    assignment_id: UUID = Field(default_factory=uuid4)

    # Tenant scope
    business_id: str
    client_id: str

    # Assignment relationship
    task_id: UUID
    staff_id: str

    # Lead responsibility
    is_lead: bool = False

    # Individual assignment lifecycle
    status: WorkAssignmentStatus = WorkAssignmentStatus.ASSIGNED

    # Assignment actor
    assigned_by_id: str

    # Timestamps
    
    @model_validator(mode="before")
    @classmethod
    def set_default_timestamps(cls, data):

        if not isinstance(data, dict):
            return data

        data = data.copy()

        now = datetime.now(timezone.utc)

        data.setdefault("assigned_at", now)
        data.setdefault("created_at", now)
        data.setdefault("updated_at", now)

        return data

    assigned_at: datetime
    created_at: datetime
    updated_at: datetime


    removed_at: Optional[datetime] = None

    # Individual work progress
    started_at: Optional[datetime] = None

    completed_at: Optional[datetime] = None
    completed_by_id: Optional[str] = None
    completion_note: Optional[str] = None

    

    # --------------------------------------------------
    # String validation
    # --------------------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "staff_id",
        "assigned_by_id",
    )
    @classmethod
    def validate_required_strings(cls, value: str) -> str:

        if not value or not value.strip():
            raise ValueError("Value cannot be empty")

        return value.strip()


    @field_validator(
        "completed_by_id",
        "completion_note",
    )
    @classmethod
    def validate_optional_progress_strings(cls, value):

        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError(
                    "Optional fields cannot contain only whitespace"
                )

        return value

    # --------------------------------------------------
    # Timestamp validation
    # --------------------------------------------------

    @field_validator(
        "assigned_at",
        "started_at",
        "completed_at",
        "removed_at",
        "created_at",
        "updated_at",
    )
    @classmethod
    def validate_aware_datetime(
        cls,
        value: Optional[datetime],
    ) -> Optional[datetime]:

        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("Timestamp must be timezone-aware")

        return value

    # --------------------------------------------------
    # Cross-field validation
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.assigned_at < self.created_at:
            raise ValueError(
                "Assignment timestamp cannot precede creation timestamp"
            )

        if self.updated_at < self.created_at:
            raise ValueError(
                "Update timestamp cannot precede creation timestamp"
            )

        if self.started_at is not None:
            if self.started_at < self.assigned_at:
                raise ValueError(
                    "Start timestamp cannot precede assignment timestamp"
                )

            if self.started_at > self.updated_at:
                raise ValueError(
                    "Start timestamp cannot exceed update timestamp"
                )

        if self.completed_at is not None:

            if self.started_at is None:
                raise ValueError(
                    "Completed assignments require a start timestamp"
                )

            if self.completed_at < self.started_at:
                raise ValueError(
                    "Completion timestamp cannot precede start timestamp"
                )

            if self.completed_at > self.updated_at:
                raise ValueError(
                    "Completion timestamp cannot exceed update timestamp"
                )

        if self.removed_at is not None:

            if self.removed_at < self.assigned_at:
                raise ValueError(
                    "Removal timestamp cannot precede assignment timestamp"
                )

            if self.removed_at > self.updated_at:
                raise ValueError(
                    "Removal timestamp cannot exceed update timestamp"
                )

        return self


    @model_validator(mode="after")
    def validate_assignment_lifecycle(self):

        if self.status == WorkAssignmentStatus.ASSIGNED:

            if any([
                self.started_at,
                self.completed_at,
                self.completed_by_id,
                self.completion_note,
            ]):
                raise ValueError(
                    "Assigned work cannot contain progress or completion metadata"
                )

        elif self.status == WorkAssignmentStatus.IN_PROGRESS:

            if self.started_at is None:
                raise ValueError(
                    "In-progress assignments require started_at"
                )

            if any([
                self.completed_at,
                self.completed_by_id,
                self.completion_note,
            ]):
                raise ValueError(
                    "In-progress assignments cannot contain completion metadata"
                )

        elif self.status == WorkAssignmentStatus.COMPLETED:

            if not self.started_at:
                raise ValueError(
                    "Completed assignments require started_at"
                )

            if not self.completed_at or not self.completed_by_id:
                raise ValueError(
                    "Completed assignments require completion timestamp and actor"
                )

        if self.completion_note and self.completed_at is None:
            raise ValueError(
                "Completion notes require completion metadata"
            )

        if (
            (self.completed_at is None)
            != (self.completed_by_id is None)
        ):
            raise ValueError(
                "completed_at and completed_by_id must be provided together"
            )

        return self