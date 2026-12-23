from datetime import datetime, timezone, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)


@pytest.fixture
def occurrence_data():
    now = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)

    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "schedule_id": uuid4(),
        "scheduled_for": datetime(
            2026, 12, 4, 2, 30, tzinfo=timezone.utc
        ),
        "created_at": now,
        "updated_at": now,
    }



def test_create_pending_occurrence(occurrence_data):

    occurrence = TaskScheduleOccurrenceRecord(**occurrence_data)

    assert occurrence.status == TaskScheduleOccurrenceStatus.PENDING
    assert occurrence.task_id is None
    assert occurrence.attempt_count == 0
    assert occurrence.generated_at is None


def test_create_generated_occurrence(occurrence_data):

    now = occurrence_data["created_at"]

    occurrence = TaskScheduleOccurrenceRecord(
        **occurrence_data,
        status=TaskScheduleOccurrenceStatus.GENERATED,
        task_id=uuid4(),
        attempt_count=1,
        last_attempt_at=now,
        generated_at=now,
    )

    assert occurrence.status == TaskScheduleOccurrenceStatus.GENERATED
    assert occurrence.task_id is not None
    assert occurrence.attempt_count == 1


def test_create_failed_occurrence(occurrence_data):

    now = occurrence_data["created_at"]

    occurrence = TaskScheduleOccurrenceRecord(
        **occurrence_data,
        status=TaskScheduleOccurrenceStatus.FAILED,
        attempt_count=1,
        last_attempt_at=now,
        failure_reason="Operational task creation failed",
    )

    assert occurrence.status == TaskScheduleOccurrenceStatus.FAILED
    assert occurrence.task_id is None
    assert occurrence.failure_reason is not None


def test_create_skipped_occurrence(occurrence_data):

    occurrence = TaskScheduleOccurrenceRecord(
        **occurrence_data,
        status=TaskScheduleOccurrenceStatus.SKIPPED,
        skip_reason="Schedule was disabled",
    )

    assert occurrence.status == TaskScheduleOccurrenceStatus.SKIPPED
    assert occurrence.skip_reason is not None


def test_occurrence_id_is_generated_automatically(occurrence_data):

    occurrence = TaskScheduleOccurrenceRecord(**occurrence_data)

    assert occurrence.occurrence_id is not None


def test_two_occurrences_have_different_ids(occurrence_data):

    first = TaskScheduleOccurrenceRecord(**occurrence_data)

    second_data = {
        **occurrence_data,
        "schedule_id": uuid4(),
    }

    second = TaskScheduleOccurrenceRecord(**second_data)

    assert first.occurrence_id != second.occurrence_id


@pytest.mark.parametrize(
    "field",
    ["business_id", "client_id", "schedule_id", "scheduled_for"],
)
def test_required_fields_cannot_be_missing(occurrence_data, field):

    data = {**occurrence_data}
    data.pop(field)

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**data)


@pytest.mark.parametrize(
    "field",
    ["business_id", "client_id"],
)
def test_tenant_ids_cannot_be_empty(occurrence_data, field):

    occurrence_data[field] = "   "

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**occurrence_data)



def test_new_pending_occurrence_has_zero_attempts(occurrence_data):

    occurrence = TaskScheduleOccurrenceRecord(**occurrence_data)

    assert occurrence.attempt_count == 0


def test_negative_attempt_count_is_rejected(occurrence_data):

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            attempt_count=-1,
        )


def test_failed_occurrence_requires_attempt_count(occurrence_data):

    now = occurrence_data["created_at"]

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.FAILED,
            attempt_count=0,
            last_attempt_at=now,
            failure_reason="Generation failed",
        )


def test_failed_occurrence_requires_last_attempt_at(occurrence_data):

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.FAILED,
            attempt_count=1,
            failure_reason="Generation failed",
        )


def test_failed_occurrence_requires_failure_reason(occurrence_data):

    now = occurrence_data["created_at"]

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.FAILED,
            attempt_count=1,
            last_attempt_at=now,
        )


def test_generated_occurrence_requires_task_id(occurrence_data):

    now = occurrence_data["created_at"]

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.GENERATED,
            attempt_count=1,
            last_attempt_at=now,
            generated_at=now,
        )


def test_generated_occurrence_requires_generated_at(occurrence_data):

    now = occurrence_data["created_at"]

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.GENERATED,
            task_id=uuid4(),
            attempt_count=1,
            last_attempt_at=now,
        )


def test_generated_occurrence_requires_attempt_metadata(occurrence_data):

    now = occurrence_data["created_at"]

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.GENERATED,
            task_id=uuid4(),
            generated_at=now,
        )



def test_skipped_occurrence_requires_skip_reason(occurrence_data):

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.SKIPPED,
        )


def test_skipped_occurrence_cannot_reference_task(occurrence_data):

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(
            **occurrence_data,
            status=TaskScheduleOccurrenceStatus.SKIPPED,
            task_id=uuid4(),
            skip_reason="Schedule disabled",
        )


@pytest.mark.parametrize(
    "field",
    [
        "scheduled_for",
        "created_at",
        "updated_at",
        "last_attempt_at",
        "generated_at",
    ],
)
def test_timestamps_must_be_timezone_aware(occurrence_data, field):

    occurrence_data[field] = datetime(2026, 12, 3, 10, 0)

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**occurrence_data)


def test_timestamps_are_normalized_to_utc(occurrence_data):

    ist = timezone(timedelta(hours=5, minutes=30))

    occurrence_data["scheduled_for"] = datetime(
        2026, 12, 4, 8, 0, tzinfo=ist
    )

    occurrence = TaskScheduleOccurrenceRecord(**occurrence_data)

    assert occurrence.scheduled_for == datetime(
        2026, 12, 4, 2, 30, tzinfo=timezone.utc
    )


def test_updated_at_cannot_be_before_created_at(occurrence_data):

    occurrence_data["updated_at"] = datetime(
        2026, 12, 2, 10, 0, tzinfo=timezone.utc
    )

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**occurrence_data)


def test_attempt_timestamp_cannot_be_before_creation(occurrence_data):

    occurrence_data["last_attempt_at"] = datetime(
        2026, 12, 2, 10, 0, tzinfo=timezone.utc
    )

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**occurrence_data)



def test_occurrence_record_is_immutable(occurrence_data):

    occurrence = TaskScheduleOccurrenceRecord(**occurrence_data)

    with pytest.raises(ValidationError):
        occurrence.status = TaskScheduleOccurrenceStatus.FAILED


def test_extra_fields_are_rejected(occurrence_data):

    occurrence_data["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        TaskScheduleOccurrenceRecord(**occurrence_data)