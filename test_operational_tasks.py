
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.operational_tasks import (
    OperationalTaskRecord,
    OperationalTaskStatus,
    TaskPriority,
    TaskPrioritySource,
    TaskSourceType,
)
from agent.activity_logs import ActivityActorType


# ------------------------------------------
# TEST DATA FACTORY
# ------------------------------------------

def make_task(**overrides):

    now = datetime.now(timezone.utc)

    data = {
        "task_id": uuid4(),
        "business_id": "hotel",
        "client_id": "gardenia",
        "department_id": uuid4(),

        "room_id": None,
        "location_id": None,

        "title": "Clean housekeeping storage",
        "description": None,

        "priority": TaskPriority.NORMAL,
        "priority_source": TaskPrioritySource.SYSTEM,

        "requires_verification": False,

        "status": OperationalTaskStatus.OPEN,

        "source_type": TaskSourceType.MANUAL,
        "source_service_request_id": None,
        "source_task_schedule_id": None,
        "source_event_id": None,

        "created_by_type": ActivityActorType.SYSTEM,
        "created_by_id": "system:development",

        "created_at": now,
        "updated_at": now,

        "completed_at": None,
        "completed_by_id": None,
        "completion_note": None,

        "verified_at": None,
        "verified_by_id": None,
        "verification_note": None,

        "cancelled_at": None,
        "cancelled_by_type": None,
        "cancelled_by_id": None,
        "cancellation_reason": None,
    }

    data.update(overrides)

    return OperationalTaskRecord(**data)


# ------------------------------------------
# TEST 1: BASIC RECORD CREATION
# ------------------------------------------

def test_create_valid_operational_task():

    task = make_task()

    assert isinstance(task.task_id, type(uuid4()))
    assert task.business_id == "hotel"
    assert task.client_id == "gardenia"
    assert task.status == OperationalTaskStatus.OPEN


def test_department_id_is_required():

    with pytest.raises(ValidationError):
        make_task(department_id=None)


def test_title_is_required():

    with pytest.raises(ValidationError):
        make_task(title="")


def test_title_is_stripped():

    task = make_task(title="  Clean Room 305  ")

    assert task.title == "Clean Room 305"


def test_description_is_optional():

    task = make_task(description=None)

    assert task.description is None


def test_description_is_stripped():

    task = make_task(description="  Replace towels  ")

    assert task.description == "Replace towels"


def test_empty_description_is_rejected():

    with pytest.raises(ValidationError):
        make_task(description="   ")


# ------------------------------------------
# TEST 2: PHYSICAL TARGET
# ------------------------------------------

def test_task_without_physical_target_is_valid():

    task = make_task(
        room_id=None,
        location_id=None
    )

    assert task.room_id is None
    assert task.location_id is None


def test_task_with_room_target_is_valid():

    room_id = uuid4()

    task = make_task(room_id=room_id)

    assert task.room_id == room_id
    assert task.location_id is None


def test_task_with_location_target_is_valid():

    location_id = uuid4()

    task = make_task(location_id=location_id)

    assert task.location_id == location_id
    assert task.room_id is None


def test_task_cannot_have_both_room_and_location():

    with pytest.raises(
        ValidationError,
        match="cannot target both"
    ):
        make_task(
            room_id=uuid4(),
            location_id=uuid4()
        )


# ------------------------------------------
# TEST 3: SOURCE PROVENANCE
# ------------------------------------------

def test_manual_task_does_not_require_source_reference():

    task = make_task(
        source_type=TaskSourceType.MANUAL
    )

    assert task.source_service_request_id is None
    assert task.source_task_schedule_id is None
    assert task.source_event_id is None


def test_manual_task_rejects_source_reference():

    with pytest.raises(
        ValidationError,
        match="Manual tasks cannot contain source references"
    ):
        make_task(
            source_type=TaskSourceType.MANUAL,
            source_service_request_id=uuid4()
        )


def test_service_request_source_is_valid():

    request_id = uuid4()

    task = make_task(
        source_type=TaskSourceType.SERVICE_REQUEST,
        source_service_request_id=request_id
    )

    assert task.source_service_request_id == request_id


def test_service_request_source_requires_reference():

    with pytest.raises(
        ValidationError,
        match="require their corresponding source reference"
    ):
        make_task(
            source_type=TaskSourceType.SERVICE_REQUEST
        )


def test_task_schedule_source_is_valid():

    schedule_id = uuid4()

    task = make_task(
        source_type=TaskSourceType.TASK_SCHEDULE,
        source_task_schedule_id=schedule_id
    )

    assert task.source_task_schedule_id == schedule_id


def test_system_event_source_is_valid():

    event_id = uuid4()

    task = make_task(
        source_type=TaskSourceType.SYSTEM_EVENT,
        source_event_id=event_id
    )

    assert task.source_event_id == event_id


def test_task_rejects_multiple_source_references():

    with pytest.raises(
        ValidationError,
        match="exactly one source reference"
    ):
        make_task(
            source_type=TaskSourceType.SERVICE_REQUEST,
            source_service_request_id=uuid4(),
            source_event_id=uuid4()
        )


# ------------------------------------------
# TEST 4: TIMESTAMP VALIDATION
# ------------------------------------------

def test_naive_timestamp_is_rejected():

    with pytest.raises(
        ValidationError,
        match="timezone-aware"
    ):
        make_task(
            created_at=datetime.now()
        )


def test_updated_at_cannot_precede_created_at():

    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValidationError,
        match="updated_at cannot be earlier"
    ):
        make_task(
            created_at=now,
            updated_at=now - timedelta(minutes=1)
        )


def test_timestamps_are_normalized_to_utc():

    from datetime import timedelta

    offset_time = datetime(
        2026, 12, 1, 10, 0,
        tzinfo=timezone(timedelta(hours=5, minutes=30))
    )

    task = make_task(
        created_at=offset_time,
        updated_at=offset_time
    )

    assert task.created_at.utcoffset() == timedelta(0)


# ------------------------------------------
# TEST 5: COMPLETION AND VERIFICATION
# ------------------------------------------

def test_open_task_cannot_have_completion_metadata():

    with pytest.raises(
        ValidationError,
        match="cannot contain completion metadata"
    ):
        make_task(
            completed_at=datetime.now(timezone.utc),
            completed_by_id="staff:101"
        )


def test_task_awaiting_verification_requires_completion():

    with pytest.raises(
        ValidationError,
        match="require completion submission metadata"
    ):
        make_task(
            status=OperationalTaskStatus.AWAITING_VERIFICATION,
            requires_verification=True
        )


def test_task_awaiting_verification_cannot_skip_verification_policy():

    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValidationError,
        match="without verification cannot await"
    ):
        make_task(
            status=OperationalTaskStatus.AWAITING_VERIFICATION,
            requires_verification=False,
            created_at=now,
            updated_at=now,
            completed_at=now,
            completed_by_id="staff:101"
        )


def test_completed_task_without_verification_is_valid():

    now = datetime.now(timezone.utc)

    task = make_task(
        status=OperationalTaskStatus.COMPLETED,
        requires_verification=False,
        completed_at=now,
        completed_by_id="staff:101"
    )

    assert task.status == OperationalTaskStatus.COMPLETED
    assert task.verified_at is None


def test_completed_task_with_verification_is_valid():

    now = datetime.now(timezone.utc)

    task = make_task(
        status=OperationalTaskStatus.COMPLETED,
        requires_verification=True,
        completed_at=now,
        completed_by_id="staff:101",
        verified_at=now + timedelta(minutes=5),
        verified_by_id="staff:202"
    )

    assert task.completed_by_id == "staff:101"
    assert task.verified_by_id == "staff:202"


def test_task_requiring_verification_cannot_complete_without_approval():

    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValidationError,
        match='must be verified before completion'
    ):
        make_task(
            status=OperationalTaskStatus.COMPLETED,
            requires_verification=True,
            completed_at=now,
            completed_by_id="staff:101"
        )


def test_verified_task_requires_completion_metadata():

    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValidationError,
        match="requires completion submission metadata"
    ):
        make_task(
            verified_at=now,
            verified_by_id="staff:202"
        )


def test_completion_actor_and_timestamp_must_match():

    with pytest.raises(
        ValidationError,
        match="must be provided together"
    ):
        make_task(
            completed_at=datetime.now(timezone.utc)
        )


# ------------------------------------------
# TEST 6: CANCELLATION
# ------------------------------------------

def test_cancelled_task_requires_cancellation_metadata():

    with pytest.raises(
        ValidationError,
        match="require cancellation timestamp"
    ):
        make_task(
            status=OperationalTaskStatus.CANCELLED
        )


def test_valid_cancelled_task():

    now = datetime.now(timezone.utc)

    task = make_task(
        status=OperationalTaskStatus.CANCELLED,
        cancelled_at=now,
        cancelled_by_type=ActivityActorType.STAFF,
        cancelled_by_id="staff:101",
        cancellation_reason="Guest cancelled the request"
    )

    assert task.status == OperationalTaskStatus.CANCELLED
    assert task.cancellation_reason == "Guest cancelled the request"


def test_non_cancelled_task_cannot_have_cancellation_metadata():

    with pytest.raises(
        ValidationError,
        match="only valid for cancelled tasks"
    ):
        make_task(
            cancelled_at=datetime.now(timezone.utc),
            cancelled_by_type=ActivityActorType.STAFF,
            cancelled_by_id="staff:101",
            cancellation_reason="No longer needed"
        )


# ------------------------------------------
# TEST 7: IMMUTABILITY AND STRICT FIELDS
# ------------------------------------------

def test_operational_task_record_is_immutable():

    task = make_task()

    with pytest.raises(ValidationError):
        task.title = "Changed title"


def test_unknown_fields_are_rejected():

    with pytest.raises(ValidationError):
        make_task(unexpected_field="not allowed")
