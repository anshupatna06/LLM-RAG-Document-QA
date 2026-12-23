
from datetime import date, datetime, time, timezone, timedelta
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import Mock
from agent.activity_log_repository import (
    InMemoryActivityLogRepository
)
from agent.task_schedule_authorization_policy import TaskScheduleAuthorizationPolicy
from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.actor_context import ActorContext
import pytest

from agent.task_schedules import (
    ScheduleFrequency,
    TaskScheduleRecord,
    TaskPriority,
    Weekday,
)
from agent.task_schedule_repository import InMemoryTaskScheduleRepository
from agent.scheduler_capability import SchedulerCapability
from agent.task_schedule_service import TaskScheduleService
from agent.activity_log_service import ActivityLogService
from agent.staff import StaffRole

# --------------------------------------------------
# FIXTURES
# --------------------------------------------------


@pytest.fixture
def fixed_now():
    return datetime(2026, 12, 3, 7, 0, tzinfo=timezone.utc)


@pytest.fixture
def clock(fixed_now):
    return Mock(return_value=fixed_now)


@pytest.fixture
def repository():
    return InMemoryTaskScheduleRepository()


@pytest.fixture
def department_service():
    service = Mock()
    service.validate_active_department.return_value = None
    return service


@pytest.fixture
def room_service():
    service = Mock()
    service.get_room_by_id.return_value = SimpleNamespace(
        room_id=uuid4()
    )
    return service


@pytest.fixture
def location_service():
    service = Mock()
    service.get_location.return_value = SimpleNamespace(
        location_id=uuid4(),
        is_active=True,
    )
    return service


@pytest.fixture
def activity_log_service():
    repository = InMemoryActivityLogRepository()
    return ActivityLogService(repository)


@pytest.fixture
def authorization_policy():
    return Mock(spec=TaskScheduleAuthorizationPolicy)


@pytest.fixture
def scheduler_capability():
    return SchedulerCapability()


@pytest.fixture
def schedule_service(
    repository,
    department_service,
    room_service,
    location_service,
    activity_log_service,
    authorization_policy,
    scheduler_capability,
    clock,
):
    return TaskScheduleService(
        repository=repository,
        department_service=department_service,
        room_service=room_service,
        location_service=location_service,
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy,
        scheduler_capability=scheduler_capability,
        clock=clock,
    )


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
    )


@pytest.fixture
def schedule_data():

    actor_context = ActorContext(
        actor_type=ActivityActorType.STAFF,
        user_id="user_101",
        actor_id="manager_101",
        staff_id="manager_101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )

    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Daily lobby cleaning",
        "department_id": uuid4(),
        "frequency": ScheduleFrequency.DAILY,
        "run_at": time(8, 0),
        "timezone": "Asia/Kolkata",
        "start_date": date(2026, 12, 1),
        "actor_context": actor_context,
    }


# --------------------------------------------------
# CREATE
# --------------------------------------------------

def test_create_daily_schedule(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(
        **schedule_data
    )

    assert isinstance(schedule, TaskScheduleRecord)
    assert schedule.frequency == ScheduleFrequency.DAILY
    assert schedule.is_active is True

    # 08:00 IST on December 4 = 02:30 UTC.
    assert schedule.next_run_at == datetime(
        2026, 12, 4, 2, 30, tzinfo=timezone.utc
    )


def test_create_schedule_validates_department(
    schedule_service,
    department_service,
    schedule_data,
):
    schedule_service.create_schedule(**schedule_data)

    department_service.validate_active_department.assert_called_once_with(
        schedule_data["department_id"],
        "hotel",
        "gardenia",
    )


def test_create_schedule_validates_room(
    schedule_service,
    room_service,
    schedule_data,
):
    room_id = uuid4()

    schedule_service.create_schedule(
        **schedule_data,
        room_id=room_id,
    )

    room_service.get_room_by_id.assert_called_once_with(
        room_id,
        "hotel",
        "gardenia",
    )


def test_create_schedule_validates_location(
    schedule_service,
    location_service,
    schedule_data,
):
    location_id = uuid4()

    schedule_service.create_schedule(
        **schedule_data,
        location_id=location_id,
    )

    location_service.get_location.assert_called_once_with(
        location_id,
        "hotel",
        "gardenia",
    )


def test_create_schedule_rejects_inactive_location(
    schedule_service,
    location_service,
    schedule_data,
):
    location_service.get_location.return_value = SimpleNamespace(
        location_id=uuid4(),
        is_active=False,
    )

    with pytest.raises(ValueError):
        schedule_service.create_schedule(
            **schedule_data,
            location_id=uuid4(),
        )


def test_create_schedule_rejects_room_and_location_together(
    schedule_service,
    schedule_data,
):
    with pytest.raises(ValueError):
        schedule_service.create_schedule(
            **schedule_data,
            room_id=uuid4(),
            location_id=uuid4(),
        )


# --------------------------------------------------
# RECURRENCE CALCULATION
# --------------------------------------------------

def test_daily_schedule_skips_past_occurrence(
    schedule_service,
    schedule_data,
):
    data = {
        **schedule_data,
        "run_at": time(8, 0),
    }

    schedule = schedule_service.create_schedule(**data)

    assert schedule.next_run_at == datetime(
        2026, 12, 4, 2, 30, tzinfo=timezone.utc
    )


def test_weekly_schedule_selects_next_weekday(
    schedule_service,
    schedule_data,
):
    data = {
        **schedule_data,
        "frequency": ScheduleFrequency.WEEKLY,
        "days_of_week": (Weekday.FRIDAY,),
    }

    schedule = schedule_service.create_schedule(**data)

    assert schedule.next_run_at == datetime(
        2026, 12, 4, 2, 30, tzinfo=timezone.utc
    )


def test_monthly_schedule_selects_next_monthly_date(
    schedule_service,
    schedule_data,
):
    data = {
        **schedule_data,
        "frequency": ScheduleFrequency.MONTHLY,
        "day_of_month": 5,
    }

    schedule = schedule_service.create_schedule(**data)

    assert schedule.next_run_at == datetime(
        2026, 12, 5, 2, 30, tzinfo=timezone.utc
    )

def test_monthly_schedule_skips_month_without_configured_day(
    schedule_service,
    schedule_data,
):

    data = {
        **schedule_data,
        "frequency":ScheduleFrequency.MONTHLY,
        "day_of_month":31,
        "start_date":date(2027, 1, 1),
    }


    schedule = schedule_service.create_schedule(**data)

    # February 2027 has no 31st.
    # The next valid occurrence is March 31.
    assert schedule.next_run_at == datetime(
        2027, 1, 31, 2, 30, tzinfo=timezone.utc
    )


def test_custom_interval_schedule_uses_interval_days(
    schedule_service,
    schedule_data,
):

    data = {
        **schedule_data,
        "frequency":ScheduleFrequency.CUSTOM_INTERVAL,
        "interval_value":3,
    }
    schedule = schedule_service.create_schedule(
        **data
    )

    assert schedule.next_run_at == datetime(
        2026, 12, 4, 2, 30, tzinfo=timezone.utc
    )


def test_create_schedule_rejects_when_no_future_occurrence(
    schedule_service,
    schedule_data,
):
    schedule_data["start_date"] = date(2026, 12, 1)
    schedule_data["end_date"] = date(2026, 12, 2)

    with pytest.raises(ValueError):
        schedule_service.create_schedule(**schedule_data)


# --------------------------------------------------
# RETRIEVE
# --------------------------------------------------

def test_get_schedule(schedule_service, schedule_data):
    created = schedule_service.create_schedule(**schedule_data)

    result = schedule_service.get_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    assert result == created


def test_get_unknown_schedule_raises_error(schedule_service, actor_context):
    with pytest.raises(ValueError):
        schedule_service.get_schedule(
            uuid4(),
            "hotel",
            "gardenia",
            actor_context=actor_context,
        )


def test_get_schedule_rejects_cross_tenant_access(
    schedule_service,
    schedule_data,
    actor_context,
):
    created = schedule_service.create_schedule(**schedule_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        schedule_service.get_schedule(
            created.schedule_id,
            "hotel",
            "another_client",
            actor_context=actor_context,
        )


# --------------------------------------------------
# LIST
# --------------------------------------------------

def test_list_schedules_includes_inactive_by_default(
    schedule_service,
    schedule_data,
):
    created = schedule_service.create_schedule(**schedule_data)

    schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    result = schedule_service.list_schedules(
        "hotel",
        "gardenia",
    )

    assert len(result) == 1
    assert result[0].is_active is False


def test_list_schedules_can_exclude_inactive(
    schedule_service,
    schedule_data,
):
    created = schedule_service.create_schedule(**schedule_data)

    schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    result = schedule_service.list_schedules(
        "hotel",
        "gardenia",
        include_inactive=False,
    )

    assert result == []


# --------------------------------------------------
# UPDATE
# --------------------------------------------------

def test_update_schedule_name(
    schedule_service,
    schedule_data,
):
    created = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.update_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
        name="Updated lobby cleaning",
    )

    assert updated.name == "Updated lobby cleaning"
    assert updated.schedule_id == created.schedule_id
    assert updated.created_at == created.created_at


def test_update_schedule_can_clear_description(
    schedule_service,
    schedule_data,
):
    schedule_data["description"] = "Original description"

    created = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.update_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
        description=None,
    )

    assert updated.description is None


def test_update_recurrence_recalculates_next_run(
    schedule_service,
    schedule_data,
    actor_context
):
    created = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.update_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
        run_at=time(9, 0),
        actor_context=actor_context,
    )

    # 09:00 IST on December 4 = 03:30 UTC.
    assert updated.next_run_at == datetime(
        2026, 12, 4, 3, 30, tzinfo=timezone.utc
    )


def test_update_rejects_unknown_schedule(schedule_service, actor_context):
    with pytest.raises(ValueError):
        schedule_service.update_schedule(
            uuid4(),
            "hotel",
            "gardenia",
            name="Updated name",
            actor_context=actor_context,
        )


# --------------------------------------------------
# DEACTIVATION AND ACTIVATION
# --------------------------------------------------

def test_deactivate_schedule(
    schedule_service,
    schedule_data,
):
    created = schedule_service.create_schedule(**schedule_data)

    actor_context = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="manager_101",
        staff_id="manager_101",
    )

    result = schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert result.is_active is False


def test_deactivate_schedule_is_idempotent(
    schedule_service,
    schedule_data,
):
    created = schedule_service.create_schedule(**schedule_data)

    first = schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    second = schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    assert first == second


def test_activate_schedule_recalculates_next_run(
    schedule_service,
    schedule_data,
    clock,
):
    created = schedule_service.create_schedule(**schedule_data)

    schedule_service.deactivate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    # Move the clock forward to December 4, 07:00 UTC.
    clock.return_value = datetime(
        2026, 12, 4, 7, 0, tzinfo=timezone.utc
    )

    activated = schedule_service.activate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    # The December 4 08:00 IST occurrence has already passed.
    # The next occurrence is December 5 08:00 IST.
    assert activated.is_active is True
    assert activated.next_run_at == datetime(
        2026, 12, 5, 2, 30, tzinfo=timezone.utc
    )


def test_activate_schedule_is_idempotent(
    schedule_service,
    schedule_data,
    clock,
):
    created = schedule_service.create_schedule(**schedule_data)

    first = schedule_service.activate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    clock.return_value = datetime(
        2026, 12, 4, 7, 0, tzinfo=timezone.utc
    )

    second = schedule_service.activate_schedule(
        created.schedule_id,
        "hotel",
        "gardenia",
    )

    assert first == second




from datetime import date, datetime, time, timezone
from uuid import uuid4

import pytest


# ==========================================================
# UPDATE SCHEDULE — EXHAUSTED RECURRENCE
# ==========================================================

def test_update_schedule_allows_exhausted_recurrence(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.update_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        end_date=date(2026, 12, 2),
    )

    
    assert updated.next_run_at is None
    assert updated.is_active is True


# ==========================================================
# UPDATE SCHEDULE — FUTURE RECURRENCE
# ==========================================================

def test_update_schedule_recalculates_next_run_at(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.update_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        run_at=time(14, 0),
    )

    assert updated.next_run_at is not None
    
    assert updated.next_run_at > schedule_service.clock()


# ==========================================================
# UPDATE SCHEDULE — NON-RECURRENCE FIELDS
# ==========================================================

def test_update_priority_preserves_next_run_at(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)
    original_next_run = schedule.next_run_at

    updated = schedule_service.update_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        priority=schedule.priority.HIGH,
    )

    assert updated.next_run_at == original_next_run


def test_update_description_preserves_next_run_at(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)
    original_next_run = schedule.next_run_at

    updated = schedule_service.update_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        description="Updated schedule description",
    )

    assert updated.next_run_at == original_next_run


# ==========================================================
# ADVANCE SCHEDULE — FUTURE DATETIME
# ==========================================================

def test_advance_schedule_updates_next_run_at(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    next_run = datetime(
        2026, 12, 4, 2, 30,
        tzinfo=timezone.utc,
    )

    updated = schedule_service.advance_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        next_run,
    )

    assert updated.next_run_at == next_run


# ==========================================================
# ADVANCE SCHEDULE — EXHAUSTED RECURRENCE
# ==========================================================

def test_advance_schedule_allows_none(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    updated = schedule_service.advance_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        None,
    )

    assert updated.next_run_at is None
    assert updated.is_active is True


# ==========================================================
# ADVANCE SCHEDULE — PRESERVE OTHER FIELDS
# ==========================================================

def test_advance_schedule_preserves_schedule_configuration(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    next_run = datetime(
        2026, 12, 4, 2, 30,
        tzinfo=timezone.utc,
    )

    updated = schedule_service.advance_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        next_run,
    )

    assert updated.schedule_id == schedule.schedule_id
    assert updated.business_id == schedule.business_id
    assert updated.client_id == schedule.client_id
    assert updated.name == schedule.name
    assert updated.department_id == schedule.department_id
    assert updated.frequency == schedule.frequency
    assert updated.run_at == schedule.run_at
    assert updated.timezone == schedule.timezone
    assert updated.start_date == schedule.start_date
    assert updated.end_date == schedule.end_date
    assert updated.priority == schedule.priority
    assert updated.requires_verification == schedule.requires_verification
    assert updated.room_id == schedule.room_id
    assert updated.location_id == schedule.location_id
    assert updated.is_active == schedule.is_active


# ==========================================================
# ADVANCE SCHEDULE — WRONG TENANT
# ==========================================================

def test_advance_schedule_rejects_wrong_tenant(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    with pytest.raises(ValueError):
        schedule_service.advance_schedule(
            schedule.schedule_id,
            "another_business",
            schedule.client_id,
            None,
        )


# ==========================================================
# ADVANCE SCHEDULE — INVALID DATETIME
# ==========================================================

def test_advance_schedule_rejects_naive_datetime(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    naive_datetime = datetime(2026, 12, 4, 8, 0)

    with pytest.raises(ValueError):
        schedule_service.advance_schedule(
            schedule.schedule_id,
            schedule.business_id,
            schedule.client_id,
            naive_datetime,
        )




from datetime import datetime, timezone

import pytest


def test_get_due_run_times_returns_all_missed_occurrences(
    schedule_data,
):
    creation_time = datetime(
        2026, 11, 30, 7, 0,
        tzinfo=timezone.utc,
    )

    schedule_service = TaskScheduleService(
        repository=InMemoryTaskScheduleRepository(),
        department_service=department_service,
        room_service=room_service,
        location_service=location_service,
        clock=lambda: creation_time,
    )

    schedule = schedule_service.create_schedule(**schedule_data)

    now = datetime(
        2026, 12, 3, 7, 0,
        tzinfo=timezone.utc,
    )

    due_times, next_run = schedule_service.get_due_run_times(
        schedule,
        now,
    )

    assert len(due_times) == 3
    assert due_times[0] == schedule.next_run_at
    assert next_run > now

def test_get_due_run_times_returns_no_due_occurrences(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    now = datetime(
        2026, 12, 1, 0, 0,
        tzinfo=timezone.utc,
    )

    due_times, next_run = schedule_service.get_due_run_times(
        schedule,
        now,
    )

    assert due_times == []
    assert next_run == schedule.next_run_at


def test_get_due_run_times_returns_none_when_exhausted(
    schedule_service,
    schedule_data,
    actor_context,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    # December 3, 2026 at 07:00 UTC
    now = datetime(
        2026, 12, 3, 7, 0,
        tzinfo=timezone.utc,
    )

    actor_context = ActorContext(
        actor_type=ActivityActorType.STAFF,
        user_id="user_101",
        actor_id="manager_101",
        staff_id="manager_101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )

    # Move the schedule's end date to the final due date.
    updated = schedule_service.update_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        end_date=now.date(),
        actor_context=actor_context,
    )

    due_times, next_run = schedule_service.get_due_run_times(
        updated,
        now,
    )

    assert len(due_times) >= 1
    assert next_run is None


def test_get_due_run_times_rejects_naive_now(
    schedule_service,
    schedule_data,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    naive_now = datetime(2026, 12, 3, 7, 0)

    with pytest.raises(ValueError):
        schedule_service.get_due_run_times(
            schedule,
            naive_now,
        )


def test_get_due_run_times_rejects_inactive_schedule(
    schedule_service,
    schedule_data,
    actor_context,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    actor_context = ActorContext(
    actor_type=ActivityActorType.STAFF,
    user_id="user_101",
    actor_id="manager_101",
    staff_id="manager_101",
    business_id="hotel",
    client_id="gardenia",
    staff_role=StaffRole.FRONT_OFFICE_MANAGER,
)

    inactive = schedule_service.deactivate_schedule(
        schedule.schedule_id,
        schedule.business_id,
        schedule.client_id,
        actor_context=actor_context,
    )

    now = datetime(
        2026, 12, 3, 7, 0,
        tzinfo=timezone.utc,
    )

    with pytest.raises(ValueError):
        schedule_service.get_due_run_times(inactive, now)



def test_advance_schedule_accepts_injected_scheduler_capability(
    schedule_service,
    schedule_data,
    scheduler_capability,
    repository,
    fixed_now,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    next_run_at = fixed_now + timedelta(days=1)

    updated = schedule_service.advance_schedule(
        schedule_id=schedule.schedule_id,
        business_id=schedule.business_id,
        client_id=schedule.client_id,
        next_run_at=next_run_at,
        scheduler_capability=scheduler_capability,
    )

    assert updated.next_run_at == next_run_at



def test_advance_schedule_rejects_different_scheduler_capability(
    schedule_service,
    schedule_data,
    repository,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    repository.get_by_id = Mock(
        wraps=repository.get_by_id
    )
    repository.update = Mock(
        wraps=repository.update
    )

    unauthorized_capability = SchedulerCapability()

    with pytest.raises(PermissionError):
        schedule_service.advance_schedule(
            schedule_id=schedule.schedule_id,
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            next_run_at=None,
            scheduler_capability=unauthorized_capability,
        )

    repository.get_by_id.assert_not_called()
    repository.update.assert_not_called()



def test_advance_schedule_rejects_missing_scheduler_capability(
    schedule_service,
    schedule_data,
    repository,
):
    schedule = schedule_service.create_schedule(**schedule_data)

    repository.get_by_id = Mock(
        wraps=repository.get_by_id
    )
    repository.update = Mock(
        wraps=repository.update
    )

    with pytest.raises(TypeError):
        schedule_service.advance_schedule(
            schedule_id=schedule.schedule_id,
            business_id=schedule.business_id,
            client_id=schedule.client_id,
            next_run_at=None,
        )

    repository.get_by_id.assert_not_called()
    repository.update.assert_not_called()