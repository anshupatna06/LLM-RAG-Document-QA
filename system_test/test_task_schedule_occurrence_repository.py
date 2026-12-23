from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceRecord,
    TaskScheduleOccurrenceStatus,
)
from agent.task_schedule_occurrence_repository import (
    InMemoryTaskScheduleOccurrenceRepository,
)

@pytest.fixture
def repository():
    return InMemoryTaskScheduleOccurrenceRepository()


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


@pytest.fixture
def occurrence(occurrence_data):
    return TaskScheduleOccurrenceRecord(**occurrence_data)


def test_add_occurrence(repository, occurrence):
    result = repository.add(occurrence)

    assert result == occurrence


def test_get_by_id_returns_occurrence(repository, occurrence):
    repository.add(occurrence)

    result = repository.get_by_id(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
    )

    assert result == occurrence


def test_get_by_id_returns_none_for_unknown_occurrence(repository):
    result = repository.get_by_id(
        uuid4(), "hotel", "gardenia"
    )

    assert result is None


def test_get_by_id_rejects_cross_tenant_access(repository, occurrence):
    repository.add(occurrence)

    result = repository.get_by_id(
        occurrence.occurrence_id,
        "hotel",
        "another_client",
    )

    assert result is None




def test_reject_duplicate_occurrence_id(repository, occurrence):
    repository.add(occurrence)

    with pytest.raises(ValueError):
        repository.add(occurrence)


def test_reject_duplicate_schedule_execution(repository, occurrence):
    repository.add(occurrence)

    duplicate = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "occurrence_id": uuid4(),
        }
    )

    with pytest.raises(ValueError):
        repository.add(duplicate)


def test_same_schedule_can_have_different_execution_times(
    repository, occurrence
):
    repository.add(occurrence)

    another = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "occurrence_id": uuid4(),
            "scheduled_for": datetime(
                2026, 12, 5, 2, 30, tzinfo=timezone.utc
            ),
        }
    )

    repository.add(another)

    assert len(
        repository.list_by_schedule(
            occurrence.schedule_id,
            occurrence.business_id,
            occurrence.client_id,
        )
    ) == 2



def test_same_execution_key_allowed_for_different_tenants(
    repository, occurrence
):
    repository.add(occurrence)

    another = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "occurrence_id": uuid4(),
            "client_id": "another_client",
        }
    )

    repository.add(another)

    assert len(
        repository.list_by_tenant("hotel", "gardenia")
    ) == 1

    assert len(
        repository.list_by_tenant("hotel", "another_client")
    ) == 1


def test_list_by_schedule_returns_only_matching_schedule(
    repository, occurrence
):
    repository.add(occurrence)

    another = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "occurrence_id": uuid4(),
            "schedule_id": uuid4(),
        }
    )

    repository.add(another)

    result = repository.list_by_schedule(
        occurrence.schedule_id,
        occurrence.business_id,
        occurrence.client_id,
    )

    assert result == [occurrence]


def test_list_by_status_returns_matching_occurrences(
    repository, occurrence
):
    repository.add(occurrence)

    now = occurrence.created_at

    failed = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "occurrence_id": uuid4(),
            "scheduled_for": datetime(
                2026, 12, 5, 2, 30, tzinfo=timezone.utc
            ),
            "status": TaskScheduleOccurrenceStatus.FAILED,
            "attempt_count": 1,
            "last_attempt_at": now,
            "failure_reason": "Task generation failed",
        }
    )

    repository.add(failed)

    result = repository.list_by_status(
        TaskScheduleOccurrenceStatus.FAILED,
        occurrence.business_id,
        occurrence.client_id,
    )

    assert result == [failed]


def test_update_occurrence(repository, occurrence):
    repository.add(occurrence)

    updated = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "status": TaskScheduleOccurrenceStatus.FAILED,
            "attempt_count": 1,
            "last_attempt_at": occurrence.created_at,
            "failure_reason": "Temporary generation failure",
            "updated_at": datetime(
                2026, 12, 3, 11, 0, tzinfo=timezone.utc
            ),
        }
    )

    result = repository.update(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        updated,
    )

    assert result == updated


def test_update_rejects_unknown_occurrence(repository, occurrence):
    with pytest.raises(ValueError):
        repository.update(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            occurrence,
        )


def test_update_rejects_changes_to_immutable_fields(
    repository, occurrence
):
    repository.add(occurrence)

    updated = TaskScheduleOccurrenceRecord(
        **{
            **occurrence.model_dump(),
            "schedule_id": uuid4(),
        }
    )

    with pytest.raises(ValueError):
        repository.update(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            updated,
        )



def test_repository_does_not_delete_occurrences(
    repository, occurrence
):
    repository.add(occurrence)

    assert repository.get_by_id(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
    ) == occurrence


def test_get_by_schedule_and_time_returns_occurrence(
    repository, occurrence
):
    repository.add(occurrence)

    result = repository.get_by_schedule_and_time(
        occurrence.schedule_id,
        occurrence.scheduled_for,
        occurrence.business_id,
        occurrence.client_id,
    )

    assert result == occurrence