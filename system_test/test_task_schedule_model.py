
from datetime import date, datetime, time, timezone
from uuid import uuid4

import pytest

from agent.task_schedules import (
    ScheduleFrequency,
    TaskScheduleRecord,
    Weekday,
)


def valid_schedule_data(**overrides):
    data = {
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Daily housekeeping",
        "department_id": uuid4(),
        "frequency": ScheduleFrequency.DAILY,
        "run_at": time(8, 0),
        "timezone": "Asia/Kolkata",
        "start_date": date(2026, 12, 1),
        "next_run_at": datetime(
            2026, 12, 4, 2, 30,
            tzinfo=timezone.utc,
        ),
        "created_by_id": "manager_101",
    }

    data.update(overrides)
    return data


def test_create_daily_schedule():
    schedule = TaskScheduleRecord.model_validate(
        valid_schedule_data()
    )

    assert schedule.frequency == ScheduleFrequency.DAILY
    assert schedule.timezone == "Asia/Kolkata"
    assert schedule.is_active is True


def test_create_weekly_schedule():
    schedule = TaskScheduleRecord.model_validate(
        valid_schedule_data(
            frequency=ScheduleFrequency.WEEKLY,
            days_of_week=(
                Weekday.MONDAY,
                Weekday.THURSDAY,
            ),
        )
    )

    assert len(schedule.days_of_week) == 2


def test_create_monthly_schedule():
    schedule = TaskScheduleRecord.model_validate(
        valid_schedule_data(
            frequency=ScheduleFrequency.MONTHLY,
            day_of_month=5,
        )
    )

    assert schedule.day_of_month == 5


def test_create_custom_interval_schedule():
    schedule = TaskScheduleRecord.model_validate(
        valid_schedule_data(
            frequency=ScheduleFrequency.CUSTOM_INTERVAL,
            interval_value=3,
        )
    )

    assert schedule.interval_value == 3


def test_weekly_schedule_requires_weekdays():
    with pytest.raises(ValueError, match="at least one weekday"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                frequency=ScheduleFrequency.WEEKLY,
            )
        )


def test_monthly_schedule_requires_day_of_month():
    with pytest.raises(ValueError, match="require day_of_month"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                frequency=ScheduleFrequency.MONTHLY,
            )
        )


def test_custom_interval_requires_interval_value():
    with pytest.raises(ValueError, match="require interval_value"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                frequency=ScheduleFrequency.CUSTOM_INTERVAL,
            )
        )


def test_reject_invalid_day_of_month():
    with pytest.raises(ValueError, match="between 1 and 31"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                frequency=ScheduleFrequency.MONTHLY,
                day_of_month=32,
            )
        )


def test_reject_invalid_timezone():
    with pytest.raises(ValueError, match="Invalid IANA timezone"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(timezone="Invalid/Timezone")
        )


def test_reject_room_and_location_together():
    with pytest.raises(ValueError, match="both a room and a location"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                room_id=uuid4(),
                location_id=uuid4(),
            )
        )


def test_reject_end_date_before_start_date():
    with pytest.raises(ValueError, match="earlier than start_date"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                end_date=date(2026, 11, 30),
            )
        )


def test_reject_naive_next_run_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        TaskScheduleRecord.model_validate(
            valid_schedule_data(
                next_run_at=datetime(2026, 12, 4, 2, 30),
            )
        )
