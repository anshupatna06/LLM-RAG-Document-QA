
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.task_schedules import (
    ScheduleFrequency,
    TaskScheduleRecord,
)
from agent.task_schedule_repository import InMemoryTaskScheduleRepository


@pytest.fixture
def repository():
    return InMemoryTaskScheduleRepository()


@pytest.fixture
def schedule_data():
    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Daily lobby cleaning",
        "department_id": uuid4(),
        "frequency": ScheduleFrequency.DAILY,
        "run_at": datetime.strptime("08:00", "%H:%M").time(),
        "timezone": "Asia/Kolkata",
        "start_date": datetime(2026, 12, 1).date(),
        "next_run_at": datetime(2026, 12, 4, 2, 30, tzinfo=timezone.utc),
        "created_by_id": "manager_101",
    }


@pytest.fixture
def schedule(schedule_data):
    return TaskScheduleRecord(**schedule_data)


# --------------------------------------------------
# CREATE
# --------------------------------------------------

def test_add_schedule(repository, schedule):
    result = repository.add(schedule)

    assert result == schedule


def test_reject_duplicate_schedule_id(repository, schedule):
    repository.add(schedule)

    duplicate = schedule.model_copy()

    with pytest.raises(ValueError):
        repository.add(duplicate)


# --------------------------------------------------
# RETRIEVE
# --------------------------------------------------

def test_get_schedule_by_id(repository, schedule):
    repository.add(schedule)

    result = repository.get_by_id(
        schedule.schedule_id,
        "hotel",
        "gardenia",
    )

    assert result == schedule


def test_get_unknown_schedule_returns_none(repository):
    result = repository.get_by_id(
        uuid4(),
        "hotel",
        "gardenia",
    )

    assert result is None


def test_get_schedule_rejects_cross_tenant_lookup(repository, schedule):
    repository.add(schedule)

    result = repository.get_by_id(
        schedule.schedule_id,
        "hotel",
        "another_client",
    )

    assert result is None


# --------------------------------------------------
# LIST
# --------------------------------------------------

def test_list_by_tenant_returns_only_matching_schedules(
    repository,
    schedule,
    schedule_data,
):
    repository.add(schedule)

    another_tenant_schedule = TaskScheduleRecord(
        **{
            **schedule_data,
            "client_id": "another_client",
            "schedule_id": uuid4(),
        }
    )

    repository.add(another_tenant_schedule)

    result = repository.list_by_tenant("hotel", "gardenia")

    assert result == [schedule]


def test_list_by_tenant_includes_inactive_schedules(
    repository,
    schedule,
):
    inactive_schedule = TaskScheduleRecord(
        **{
            **schedule.model_dump(),
            "is_active": False,
        }
    )

    repository.add(inactive_schedule)

    result = repository.list_by_tenant("hotel", "gardenia")

    assert inactive_schedule in result


def test_list_active_by_tenant_excludes_inactive_schedules(
    repository,
    schedule,
):
    inactive_schedule = TaskScheduleRecord(
        **{
            **schedule.model_dump(),
            "schedule_id":uuid4(),
            "is_active": False,
        }
    )

    repository.add(schedule)
    repository.add(inactive_schedule)

    result = repository.list_active_by_tenant("hotel", "gardenia")

    assert result == [schedule]


# --------------------------------------------------
# UPDATE
# --------------------------------------------------

def test_update_schedule(repository, schedule):
    repository.add(schedule)

    updated_schedule = TaskScheduleRecord(
        **{
            **schedule.model_dump(),
            "name": "Updated lobby cleaning",
            "updated_at": datetime.now(timezone.utc),
        }
    )

    result = repository.update(
        schedule.schedule_id,
        "hotel",
        "gardenia",
        updated_schedule,
    )

    assert result.name == "Updated lobby cleaning"

    stored = repository.get_by_id(
        schedule.schedule_id,
        "hotel",
        "gardenia",
    )

    assert stored == updated_schedule


def test_update_unknown_schedule_raises_error(
    repository,
    schedule,
):
    with pytest.raises(ValueError):
        repository.update(
            schedule.schedule_id,
            "hotel",
            "gardenia",
            schedule,
        )


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("schedule_id", uuid4()),
        ("business_id", "clinic"),
        ("client_id", "another_client"),
    ],
)
def test_update_rejects_immutable_identity_fields(
    repository,
    schedule,
    field,
    new_value,
):
    repository.add(schedule)

    updated_data = schedule.model_dump()
    updated_data[field] = new_value

    updated_schedule = TaskScheduleRecord(**updated_data)

    with pytest.raises(ValueError):
        repository.update(
            schedule.schedule_id,
            "hotel",
            "gardenia",
            updated_schedule,
        )


# def test_update_rejects_created_at_modification(
#     repository,
#     schedule,
# ):
#     repository.add(schedule)

#     updated_data = schedule.model_dump()
#     updated_data["created_at"] = (
#         datetime.now(timezone.utc)
#     )

#     updated_schedule = TaskScheduleRecord(**updated_data)

#     print("Original:", schedule.created_at)
#     print("Updated:", updated_schedule.created_at)

#     assert schedule.created_at != updated_schedule.created_at

#     with pytest.raises(ValueError):
#         repository.update(
#             schedule.schedule_id,
#             "hotel",
#             "gardenia",
#             updated_schedule,
#         )


def test_update_rejects_created_at_modification(
    repository,
    schedule,
):
    repository.add(schedule)

    updated_data = schedule.model_dump()
    updated_data["created_at"] = datetime(
        2025, 1, 1, tzinfo=timezone.utc
    )

    updated_schedule = TaskScheduleRecord(**updated_data)

    assert updated_schedule.created_at != schedule.created_at

    with pytest.raises(
        ValueError,
        match="created_at cannot be modified",
    ):
        repository.update(
            schedule.schedule_id,
            "hotel",
            "gardenia",
            updated_schedule,
        )