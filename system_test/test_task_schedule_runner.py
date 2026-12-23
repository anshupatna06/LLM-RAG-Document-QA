# from datetime import date, datetime, time, timedelta, timezone
# from unittest.mock import Mock
# from uuid import uuid4

# import pytest

# from agent.task_schedules import ScheduleFrequency
# from agent.task_schedule_repository import InMemoryTaskScheduleRepository
# from agent.task_schedule_service import TaskScheduleService

# from agent.task_schedule_occurrence_repository import (
#     InMemoryTaskScheduleOccurrenceRepository,
# )
# from agent.task_schedule_occurrence_service import (
#     TaskScheduleOccurrenceService,
# )
# from agent.task_schedule_occurrences import (
#     TaskScheduleOccurrenceStatus,
# )

# from agent.operational_tasks import (
#     InMemoryOperationalTaskRepository,
#     OperationalTaskService,
#     TaskSourceType,
# )

# from agent.departments import InMemoryDepartmentRepository
# from agent.departments import DepartmentService

# from agent.locations import InMemoryLocationRepository
# from agent.locations import LocationService
# from agent.scheduler_capability import SchedulerCapability

# from agent.activity_log_repository import InMemoryActivityLogRepository
# from agent.activity_log_service import ActivityLogService
# from agent.activity_logs import ActivityActorType

# from agent.task_schedule_runner import TaskScheduleRunner


# from agent.activity_log_service import ActivityLogService
# from agent.actor_context import ActorContext
# from agent.activity_logs import (
#     ActivityActorType,
#     ActivityCategory,
# )
# from agent.activity_log_repository import (
#     InMemoryActivityLogRepository,
# )
# from agent.user_repository import InMemoryUserRepository
# from agent.user_service import UserService
# from agent.room_authorization_policy import RoomAuthorizationPolicy
# from unittest.mock import MagicMock
# from agent.task_schedule_authorization_policy import TaskScheduleAuthorizationPolicy
# # ==================================================
# # FIXTURES
# # ==================================================

# # @pytest.fixture
# # def staff_repository():
# #     return InMemoryStaffRepository()

# @pytest.fixture
# def activity_log_repository():
#     return InMemoryActivityLogRepository()


# @pytest.fixture
# def activity_log_service(activity_log_repository):
#     return ActivityLogService(activity_log_repository)


# @pytest.fixture
# def authorization_policy():
#     return Mock(spec=TaskScheduleAuthorizationPolicy)


# @pytest.fixture
# def scheduler_capability():
#     return SchedulerCapability()


# @pytest.fixture
# def runner_now():
#     return datetime(2026, 12, 3, 7, 0, tzinfo=timezone.utc)


# @pytest.fixture
# def runner_clock(runner_now):
#     return Mock(return_value=runner_now)


# @pytest.fixture
# def runner_department_service():
#     service = Mock()
#     service.validate_active_department.return_value = None
#     return service




# @pytest.fixture
# def authorization_service():
#     return MagicMock()


# @pytest.fixture
# def staff_service():
#     return MagicMock()


# @pytest.fixture
# def tenant_membership_service():
#     return MagicMock()


# @pytest.fixture
# def room_repository():
#     return MagicMock()


# @pytest.fixture
# def policy(
#     authorization_service,
#     staff_service,
#     tenant_membership_service,
#     room_repository,
# ):
#     return RoomAuthorizationPolicy(
#         authorization_service=authorization_service,
#         staff_service=staff_service,
#         tenant_membership_service=tenant_membership_service,
#         room_repository=room_repository,
#     )









# @pytest.fixture
# def runner_location_service(activity_log_service, policy):
#     return LocationService(
#         InMemoryLocationRepository(),
#         activity_log_service=activity_log_service,
#         authorization_policy=policy
#     )


# @pytest.fixture
# def runner_activity_log_service():
#     repository = InMemoryActivityLogRepository()
#     return ActivityLogService(repository)


# @pytest.fixture
# def runner_schedule_repository():
#     return InMemoryTaskScheduleRepository()


# @pytest.fixture
# def runner_occurrence_repository():
#     return InMemoryTaskScheduleOccurrenceRepository()


# @pytest.fixture
# def runner_task_repository():
#     return InMemoryOperationalTaskRepository()


# @pytest.fixture
# def runner_service_clock(runner_now):
#     return Mock(return_value=runner_now)

# @pytest.fixture
# def runner_schedule_service(
#     runner_schedule_repository,
#     runner_department_service,
#     runner_location_service,
#     runner_service_clock,
#     activity_log_service,
#     authorization_policy,
#     scheduler_capability
# ):
#     return TaskScheduleService(
#         repository=runner_schedule_repository,
#         department_service=runner_department_service,
#         room_service=None,
#         location_service=runner_location_service,
#         clock=runner_service_clock,
#         activity_log_service=activity_log_service,
#         authorization_policy=authorization_policy,
#         scheduler_capability=scheduler_capability,
#     )


# @pytest.fixture
# def runner_occurrence_service(
#     runner_occurrence_repository,
#     runner_service_clock,
#     scheduler_capability,
#     activity_log_service
# ):
#     return TaskScheduleOccurrenceService(
#         repository=runner_occurrence_repository,
#         clock=runner_service_clock,
#         scheduler_capability=scheduler_capability,
#         activity_log_service=activity_log_service,
#     )


# @pytest.fixture
# def runner_operational_task_service(
#     runner_task_repository,
#     runner_department_service,
#     runner_location_service,
#     runner_activity_log_service,
# ):
#     return OperationalTaskService(
#         repository=runner_task_repository,
#         department_service=runner_department_service,
#         location_service=runner_location_service,
#         room_service=None,
#         activity_log_service=runner_activity_log_service,
#     )


# @pytest.fixture
# def task_schedule_runner(
#     runner_schedule_service,
#     runner_occurrence_service,
#     runner_operational_task_service,
#     runner_clock,
# ):
#     return TaskScheduleRunner(
#         task_schedule_service=runner_schedule_service,
#         occurrence_service=runner_occurrence_service,
#         operational_task_service=runner_operational_task_service,
#         clock=runner_clock,
#     )



# @pytest.fixture
# def runner_schedule_data():
#     return {
#         "business_id": "hotel",
#         "client_id": "gardenia",
#         "name": "Daily lobby cleaning",
#         "description": "Clean and inspect the hotel lobby",
#         "department_id": uuid4(),
#         "frequency": ScheduleFrequency.DAILY,
#         "run_at": time(8, 0),
#         "timezone": "Asia/Kolkata",
#         "start_date": date(2026, 12, 1),
#         "created_by_id": "manager_101",
#     }


# @pytest.fixture
# def runner_schedule(
#     runner_schedule_service,
#     runner_schedule_data,
# ):
#     return runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )


# @pytest.fixture
# def due_schedule(
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     # The schedule is due on December 4 at 02:30 UTC.
#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     return schedule



# def run_runner(runner):
#     return runner.run_due_schedules(
#         business_id="hotel",
#         client_id="gardenia",
#     )


# def create_occurrence(
#     occurrence_service,
#     schedule,
#     scheduled_for,
# ):
#     return occurrence_service.create_occurrence(
#         business_id=schedule.business_id,
#         client_id=schedule.client_id,
#         schedule_id=schedule.schedule_id,
#         scheduled_for=scheduled_for,
#     )


# def get_schedule_occurrences(occurrence_service, schedule):
#     return occurrence_service.list_occurrences(
#         business_id=schedule.business_id,
#         client_id=schedule.client_id,
#         schedule_id=schedule.schedule_id,
#     )


# def assert_result(
#     result,
#     *,
#     schedules_processed=0,
#     occurrences_created=0,
#     tasks_generated=0,
#     occurrences_skipped=0,
#     failures=0,
# ):
#     assert result == {
#         "schedules_processed": schedules_processed,
#         "occurrences_created": occurrences_created,
#         "tasks_generated": tasks_generated,
#         "occurrences_skipped": occurrences_skipped,
#         "failures": failures,
#     }



# def test_runner_generates_task_for_one_due_occurrence(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_operational_task_service,
# ):
#     result = run_runner(task_schedule_runner)

#     assert_result(
#         result,
#         schedules_processed=1,
#         occurrences_created=1,
#         tasks_generated=1,
#     )

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1

#     occurrence = occurrences[0]

#     assert occurrence.status.value == "generated"
#     assert occurrence.task_id is not None

#     task = runner_operational_task_service.get_task(
#         occurrence.task_id,
#         "hotel",
#         "gardenia",
#     )

#     assert task is not None
#     assert task.source_type == TaskSourceType.TASK_SCHEDULE
#     assert task.source_task_schedule_id == due_schedule.schedule_id
#     assert task.source_schedule_occurrence_id == occurrence.occurrence_id



# def test_runner_does_not_process_future_schedule(
#     task_schedule_runner,
#     runner_schedule,
#     runner_occurrence_service,
# ):
#     result = run_runner(task_schedule_runner)

#     assert_result(result)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         runner_schedule,
#     )

#     assert occurrences == []



# def test_runner_does_not_process_inactive_schedule(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule,
#     runner_occurrence_service,
# ):
#     runner_schedule_service.deactivate_schedule(
#         runner_schedule.schedule_id,
#         "hotel",
#         "gardenia",
#     )

#     result = run_runner(task_schedule_runner)

#     assert_result(result)

#     assert get_schedule_occurrences(
#         runner_occurrence_service,
#         runner_schedule,
#     ) == []


# def test_runner_processes_multiple_due_schedules(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
# ):
#     first_schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     second_data = {
#         **runner_schedule_data,
#         "name": "Daily restaurant cleaning",
#         "department_id": uuid4(),
#     }

#     second_schedule = runner_schedule_service.create_schedule(
#         **second_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     result = run_runner(task_schedule_runner)

#     assert_result(
#         result,
#         schedules_processed=2,
#         occurrences_created=2,
#         tasks_generated=2,
#     )


# def test_runner_processes_only_requested_tenant(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     requested_schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     other_tenant_data = {
#         **runner_schedule_data,
#         "business_id": "hotel",
#         "client_id": "another_client",
#         "name": "Other tenant cleaning",
#     }

#     other_schedule = runner_schedule_service.create_schedule(
#         **other_tenant_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     result = run_runner(task_schedule_runner)

#     assert_result(
#         result,
#         schedules_processed=1,
#         occurrences_created=1,
#         tasks_generated=1,
#     )

#     assert get_schedule_occurrences(
#         runner_occurrence_service,
#         requested_schedule,
#     )

#     assert get_schedule_occurrences(
#         runner_occurrence_service,
#         other_schedule,
#     ) == []


# def test_runner_uses_single_clock_value_per_run(
#     task_schedule_runner,
#     due_schedule,
#     runner_clock,
# ):
#     runner_clock.reset_mock()

#     run_runner(task_schedule_runner)

#     runner_clock.assert_called_once()



# def test_runner_creates_records_for_all_missed_occurrences(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 6, 3, 0, tzinfo=timezone.utc
#     )

#     result = run_runner(task_schedule_runner)

#     assert result["occurrences_created"] == 3

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         schedule,
#     )

#     assert len(occurrences) == 3



# def test_runner_generates_task_only_for_latest_pending_occurrence(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 6, 3, 0, tzinfo=timezone.utc
#     )

#     result = run_runner(task_schedule_runner)

#     assert result["tasks_generated"] == 1

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         schedule,
#     )

#     generated = [
#         occurrence
#         for occurrence in occurrences
#         if occurrence.status.value == "generated"
#     ]

#     assert len(generated) == 1

#     # The latest due occurrence should be the one generated.
#     assert generated[0].scheduled_for == datetime(
#         2026, 12, 6, 2, 30, tzinfo=timezone.utc
#     )



# def test_runner_marks_older_pending_occurrences_as_skipped(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 6, 3, 0, tzinfo=timezone.utc
#     )

#     run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         schedule,
#     )

#     skipped = [
#         occurrence
#         for occurrence in occurrences
#         if occurrence.status.value == "skipped"
#     ]

#     assert len(skipped) == 2

#     for occurrence in skipped:
#         assert occurrence.skip_reason is not None



# def test_runner_does_not_fallback_when_latest_occurrence_failed(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 6, 3, 0, tzinfo=timezone.utc
#     )

#     latest_time = datetime(
#         2026, 12, 6, 2, 30, tzinfo=timezone.utc
#     )

#     latest = create_occurrence(
#         runner_occurrence_service,
#         schedule,
#         latest_time,
#     )

#     runner_occurrence_service.mark_as_failed(
#         latest.occurrence_id,
#         "hotel",
#         "gardenia",
#         "Simulated previous task-generation failure",
#     )

#     result = run_runner(task_schedule_runner)

#     assert result["tasks_generated"] == 0

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         schedule,
#     )

#     latest_after = next(
#         occurrence
#         for occurrence in occurrences
#         if occurrence.occurrence_id == latest.occurrence_id
#     )

#     assert latest_after.status.value == "failed"



# def test_runner_does_not_duplicate_generated_task(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_task_repository,
# ):
#     first_result = run_runner(task_schedule_runner)

#     assert first_result["tasks_generated"] == 1

#     tasks_before = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     second_result = run_runner(task_schedule_runner)

#     tasks_after = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks_before) == 1
#     assert len(tasks_after) == 1
#     assert second_result["tasks_generated"] == 0



# def test_runner_reuses_existing_pending_occurrence(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
# ):
#     scheduled_for = due_schedule.next_run_at

#     existing = create_occurrence(
#         runner_occurrence_service,
#         due_schedule,
#         scheduled_for,
#     )

#     result = run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1
#     assert occurrences[0].occurrence_id == existing.occurrence_id
#     assert occurrences[0].status.value == "generated"
#     assert result["occurrences_created"] == 0
#     assert result["tasks_generated"] == 1



# def test_runner_reconciles_existing_task_with_pending_occurrence(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_operational_task_service,
# ):
#     occurrence = create_occurrence(
#         runner_occurrence_service,
#         due_schedule,
#         due_schedule.next_run_at,
#     )

#     task = runner_operational_task_service.create_task(
#         business_id="hotel",
#         client_id="gardenia",
#         department_id=due_schedule.department_id,
#         title=due_schedule.name,
#         description=due_schedule.description,
#         priority=due_schedule.priority,
#         requires_verification=due_schedule.requires_verification,
#         created_by_type=ActivityActorType.SYSTEM,
#         created_by_id="system",
#         source_type=TaskSourceType.TASK_SCHEDULE,
#         source_task_schedule_id=due_schedule.schedule_id,
#         source_schedule_occurrence_id=occurrence.occurrence_id,
#     )

#     result = run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1
#     assert occurrences[0].status.value == "generated"
#     assert occurrences[0].task_id == task.task_id
#     assert result["tasks_generated"] == 0



# def test_runner_preserves_existing_generated_occurrence(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
# ):
#     occurrence = create_occurrence(
#         runner_occurrence_service,
#         due_schedule,
#         due_schedule.next_run_at,
#     )

#     task_id = uuid4()

#     runner_occurrence_service.mark_as_generated(
#         occurrence.occurrence_id,
#         "hotel",
#         "gardenia",
#         task_id,
#     )

#     result = run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1
#     assert occurrences[0].status.value == "generated"
#     assert occurrences[0].task_id == task_id
#     assert result["tasks_generated"] == 0



# def test_runner_marks_occurrence_failed_when_task_creation_fails(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_operational_task_service,
# ):
#     runner_operational_task_service.create_task = Mock(
#         side_effect=ValueError("Simulated task creation failure")
#     )

#     result = run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1
#     assert occurrences[0].status.value == "failed"
#     assert occurrences[0].failure_reason is not None
#     assert result["failures"] == 1
#     assert result["tasks_generated"] == 0



# def test_runner_continues_after_one_schedule_fails(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_operational_task_service,
#     runner_task_repository,
# ):
#     first_schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     second_schedule = runner_schedule_service.create_schedule(
#         **{
#             **runner_schedule_data,
#             "name": "Second daily cleaning",
#             "department_id": uuid4(),
#         }
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     original_create_task = runner_operational_task_service.create_task

#     def create_task_with_one_failure(**kwargs):
#         if kwargs["source_task_schedule_id"] == first_schedule.schedule_id:
#             raise ValueError("Simulated failure")

#         return original_create_task(**kwargs)

#     runner_operational_task_service.create_task = create_task_with_one_failure

#     result = run_runner(task_schedule_runner)

#     assert result["schedules_processed"] == 2
#     assert result["failures"] == 1
#     assert result["tasks_generated"] == 1

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1
#     assert tasks[0].source_task_schedule_id == second_schedule.schedule_id



# def test_runner_does_not_mark_failed_when_occurrence_update_fails(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_task_repository,
# ):
#     runner_occurrence_service.mark_as_generated = Mock(
#         side_effect=RuntimeError("Simulated occurrence update failure")
#     )

#     result = run_runner(task_schedule_runner)

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1
#     assert tasks[0].source_schedule_occurrence_id is not None

#     # The failure is in reconciliation/persistence, not task creation.
#     assert result["tasks_generated"] == 0
#     assert result["failures"] == 1



# def test_runner_advances_schedule_after_successful_processing(
#     task_schedule_runner,
#     due_schedule,
#     runner_schedule_service,
# ):
#     result = run_runner(task_schedule_runner)

#     updated_schedule = runner_schedule_service.get_schedule(
#         due_schedule.schedule_id,
#         "hotel",
#         "gardenia",
#     )

#     assert result["tasks_generated"] == 1

#     assert updated_schedule.next_run_at == datetime(
#         2026, 12, 5, 2, 30, tzinfo=timezone.utc
#     )



# def test_runner_sets_next_run_at_none_when_schedule_exhausted(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
# ):
#     data = {
#         **runner_schedule_data,
#         "start_date": date(2026, 12, 4),
#         "end_date": date(2026, 12, 4),
#     }

#     schedule = runner_schedule_service.create_schedule(**data)

#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     run_runner(task_schedule_runner)

#     updated_schedule = runner_schedule_service.get_schedule(
#         schedule.schedule_id,
#         "hotel",
#         "gardenia",
#     )

#     assert updated_schedule.next_run_at is None
#     assert updated_schedule.is_active is True



# def test_runner_advances_schedule_after_latest_occurrence_failed(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_clock.return_value = datetime(
#         2026, 12, 4, 3, 0, tzinfo=timezone.utc
#     )

#     occurrence = create_occurrence(
#         runner_occurrence_service,
#         schedule,
#         schedule.next_run_at,
#     )

#     runner_occurrence_service.mark_as_failed(
#         occurrence.occurrence_id,
#         "hotel",
#         "gardenia",
#         "Previous attempt failed",
#     )

#     run_runner(task_schedule_runner)

#     updated_schedule = runner_schedule_service.get_schedule(
#         schedule.schedule_id,
#         "hotel",
#         "gardenia",
#     )

#     assert updated_schedule.next_run_at == datetime(
#         2026, 12, 5, 2, 30, tzinfo=timezone.utc
#     )

#     updated_occurrence = runner_occurrence_service.get_occurrence(
#         occurrence.occurrence_id,
#         "hotel",
#         "gardenia",
#     )

#     assert updated_occurrence.status.value == "failed"


# def test_runner_sets_correct_schedule_provenance(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
#     runner_task_repository,
# ):
#     run_runner(task_schedule_runner)

#     occurrences = get_schedule_occurrences(
#         runner_occurrence_service,
#         due_schedule,
#     )

#     assert len(occurrences) == 1

#     occurrence = occurrences[0]

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1

#     task = tasks[0]

#     assert task.source_type == TaskSourceType.TASK_SCHEDULE
#     assert task.source_task_schedule_id == due_schedule.schedule_id
#     assert task.source_schedule_occurrence_id == occurrence.occurrence_id


# def test_runner_preserves_schedule_task_configuration(
#     task_schedule_runner,
#     due_schedule,
#     runner_task_repository,
# ):
#     run_runner(task_schedule_runner)

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1

#     task = tasks[0]

#     assert task.department_id == due_schedule.department_id
#     assert task.title == due_schedule.name
#     assert task.description == due_schedule.description
#     assert task.priority == due_schedule.priority
#     assert task.requires_verification == due_schedule.requires_verification



# def test_runner_creates_task_with_correct_tenant(
#     task_schedule_runner,
#     due_schedule,
#     runner_task_repository,
# ):
#     run_runner(task_schedule_runner)

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1

#     assert tasks[0].business_id == "hotel"
#     assert tasks[0].client_id == "gardenia"


# def test_runner_uses_system_as_task_creator(
#     task_schedule_runner,
#     due_schedule,
#     runner_task_repository,
# ):
#     run_runner(task_schedule_runner)

#     tasks = runner_task_repository.list_by_tenant(
#         "hotel",
#         "gardenia",
#     )

#     assert len(tasks) == 1

#     assert tasks[0].created_by_type == ActivityActorType.SYSTEM
#     assert tasks[0].created_by_id == "system"



# def test_runner_preserves_existing_skipped_occurrence(
#     task_schedule_runner,
#     due_schedule,
#     runner_occurrence_service,
# ):
#     occurrence = create_occurrence(
#         runner_occurrence_service,
#         due_schedule,
#         due_schedule.next_run_at,
#     )

#     runner_occurrence_service.mark_as_skipped(
#         occurrence.occurrence_id,
#         "hotel",
#         "gardenia",
#         "Previously superseded",
#     )

#     run_runner(task_schedule_runner)

#     updated = runner_occurrence_service.get_occurrence(
#         occurrence.occurrence_id,
#         "hotel",
#         "gardenia",
#     )

#     assert updated.status.value == "skipped"
#     assert updated.skip_reason == "Previously superseded"


# def test_runner_ignores_active_schedule_without_next_run(
#     task_schedule_runner,
#     runner_schedule_service,
#     runner_schedule_data,
#     runner_clock,
#     runner_occurrence_service,
# ):
#     schedule = runner_schedule_service.create_schedule(
#         **runner_schedule_data
#     )

#     runner_schedule_service.advance_schedule(
#         schedule.schedule_id,
#         "hotel",
#         "gardenia",
#         next_run_at=None,
#     )

#     result = run_runner(task_schedule_runner)

#     assert_result(result)

#     assert get_schedule_occurrences(
#         runner_occurrence_service,
#         schedule,
#     ) == []





from datetime import date, datetime, time, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService

from agent.scheduler_capability import SchedulerCapability

from agent.task_schedules import ScheduleFrequency
from agent.task_schedule_repository import InMemoryTaskScheduleRepository
from agent.task_schedule_service import TaskScheduleService
from agent.task_schedule_runner import TaskScheduleRunner
from agent.task_schedule_authorization_policy import (
    TaskScheduleAuthorizationPolicy,
)

from agent.task_schedule_occurrence_repository import (
    InMemoryTaskScheduleOccurrenceRepository,
)
from agent.task_schedule_occurrence_service import (
    TaskScheduleOccurrenceService,
)
from agent.task_schedule_occurrence_authorization_policy import (
    TaskScheduleOccurrenceAuthorizationPolicy,
)

from agent.departments import DepartmentService
from agent.locations import LocationService


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def scheduler_capability():
    return SchedulerCapability()


@pytest.fixture
def runner_actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test-runner",
    )


@pytest.fixture
def runner_now():
    return datetime(
        2026, 12, 3, 7, 0, tzinfo=timezone.utc
    )


@pytest.fixture
def runner_clock(runner_now):
    return Mock(return_value=runner_now)


@pytest.fixture
def runner_service_clock(runner_now):
    return Mock(return_value=runner_now)


@pytest.fixture
def activity_log_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_log_repository):
    return ActivityLogService(activity_log_repository)


@pytest.fixture
def runner_schedule_repository():
    return InMemoryTaskScheduleRepository()


@pytest.fixture
def runner_occurrence_repository():
    return InMemoryTaskScheduleOccurrenceRepository()


@pytest.fixture
def authorization_policy():
    return Mock(spec=TaskScheduleAuthorizationPolicy)


@pytest.fixture
def occurrence_authorization_policy():
    return Mock(spec=TaskScheduleOccurrenceAuthorizationPolicy)


@pytest.fixture
def runner_department_service():
    service = Mock(spec=DepartmentService)
    service.validate_active_department.return_value = None
    return service


@pytest.fixture
def runner_location_service():
    return Mock(spec=LocationService)


@pytest.fixture
def runner_schedule_service(
    runner_schedule_repository,
    runner_department_service,
    runner_location_service,
    runner_service_clock,
    activity_log_service,
    authorization_policy,
    scheduler_capability,
):
    return TaskScheduleService(
        repository=runner_schedule_repository,
        department_service=runner_department_service,
        room_service=None,
        location_service=runner_location_service,
        clock=runner_service_clock,
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy,
        scheduler_capability=scheduler_capability,
    )


@pytest.fixture
def runner_occurrence_service(
    runner_occurrence_repository,
    runner_service_clock,
    scheduler_capability,
    activity_log_service,
    occurrence_authorization_policy,
):
    return TaskScheduleOccurrenceService(
        repository=runner_occurrence_repository,
        activity_log_service=activity_log_service,
        scheduler_capability=scheduler_capability,
        authorization_policy=occurrence_authorization_policy,
        clock=runner_service_clock,
    )




@pytest.fixture
def runner_operational_task_service(scheduler_capability):

    expected_scheduler_capability = scheduler_capability

    service = Mock()
    service.generated_tasks = {}

    def get_existing_task(
        *,
        source_schedule_occurrence_id,
        business_id,
        client_id,
    ):
        task = service.generated_tasks.get(
            source_schedule_occurrence_id
        )

        if task is None:
            return None

        if (
            task.business_id != business_id
            or task.client_id != client_id
        ):
            return None

        return task

    def create_task(
        *,
        schedule_id,
        occurrence_id,
        business_id,
        client_id,
        scheduler_capability,
    ):
        # Verify that the runner passes the exact shared instance.
        assert scheduler_capability is expected_scheduler_capability

        task = SimpleNamespace(
            task_id=uuid4(),
            schedule_id=schedule_id,
            occurrence_id=occurrence_id,
            business_id=business_id,
            client_id=client_id,
        )

        service.generated_tasks[occurrence_id] = task
        return task

    service.get_task_by_schedule_occurrence.side_effect = (
        get_existing_task
    )

    service.create_task_from_schedule.side_effect = create_task

    return service


    


@pytest.fixture
def task_schedule_runner(
    runner_schedule_service,
    runner_occurrence_service,
    runner_operational_task_service,
    scheduler_capability,
    runner_clock,
):
    return TaskScheduleRunner(
        task_schedule_service=runner_schedule_service,
        occurrence_service=runner_occurrence_service,
        operational_task_service=runner_operational_task_service,
        scheduler_capability=scheduler_capability,
        clock=runner_clock,
    )


@pytest.fixture
def runner_schedule_data():
    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Daily lobby cleaning",
        "description": "Clean and inspect the hotel lobby",
        "department_id": uuid4(),
        "frequency": ScheduleFrequency.DAILY,
        "run_at": time(8, 0),
        "timezone": "Asia/Kolkata",
        "start_date": date(2026, 12, 1),
    }


@pytest.fixture
def runner_schedule(
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
):
    return runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )


@pytest.fixture
def due_schedule(
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
):
    schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    # 08:00 Asia/Kolkata = 02:30 UTC.
    runner_clock.return_value = datetime(
        2026, 12, 4, 3, 0, tzinfo=timezone.utc
    )

    return schedule


# ============================================================
# HELPERS
# ============================================================

def run_runner(runner, business_id="hotel", client_id="gardenia"):
    return runner.run_due_schedules(
        business_id=business_id,
        client_id=client_id,
    )


def create_occurrence(
    occurrence_service,
    schedule,
    scheduled_for,
    scheduler_capability,
):
    return occurrence_service.create_occurrence(
        business_id=schedule.business_id,
        client_id=schedule.client_id,
        schedule_id=schedule.schedule_id,
        scheduled_for=scheduled_for,
        scheduler_capability=scheduler_capability,
    )


def get_schedule_occurrences(
    occurrence_service,
    schedule,
    runner_actor_context,
):
    return occurrence_service.list_occurrences(
        business_id=schedule.business_id,
        client_id=schedule.client_id,
        schedule_id=schedule.schedule_id,
        actor_context=runner_actor_context,
    )



def create_tenant_schedule(
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    *,
    business_id,
    client_id,
):
    schedule_data = {
        **runner_schedule_data,
        "business_id": business_id,
        "client_id": client_id,
    }

    return runner_schedule_service.create_schedule(
        **schedule_data,
        actor_context=runner_actor_context,
    )



def assert_result(
    result,
    *,
    schedules_processed=0,
    occurrences_created=0,
    tasks_generated=0,
    occurrences_skipped=0,
    failures=0,
):
    assert result == {
        "schedules_processed": schedules_processed,
        "occurrences_created": occurrences_created,
        "tasks_generated": tasks_generated,
        "occurrences_skipped": occurrences_skipped,
        "failures": failures,
    }


# ============================================================
# BASIC SCHEDULING
# ============================================================

def test_runner_generates_task_for_one_due_occurrence(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_actor_context,
):
    result = run_runner(task_schedule_runner)

    assert_result(
        result,
        schedules_processed=1,
        occurrences_created=1,
        tasks_generated=1,
    )

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        due_schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 1

    occurrence = occurrences[0]

    assert occurrence.status.value == "generated"
    assert occurrence.task_id is not None


def test_runner_does_not_process_future_schedule(
    task_schedule_runner,
    runner_schedule,
    runner_occurrence_service,
    runner_actor_context,
):
    result = run_runner(task_schedule_runner)

    assert_result(result)

    assert get_schedule_occurrences(
        runner_occurrence_service,
        runner_schedule,
        runner_actor_context,
    ) == []


def test_runner_does_not_process_inactive_schedule(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule,
    runner_actor_context,
    runner_occurrence_service,
):
    runner_schedule_service.deactivate_schedule(
        schedule_id=runner_schedule.schedule_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=runner_actor_context,
    )

    result = run_runner(task_schedule_runner)

    assert_result(result)

    assert get_schedule_occurrences(
        runner_occurrence_service,
        runner_schedule,
        runner_actor_context,
    ) == []


def test_runner_processes_multiple_due_schedules(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
):
    runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    second_data = {
        **runner_schedule_data,
        "name": "Daily restaurant cleaning",
        "department_id": uuid4(),
    }

    runner_schedule_service.create_schedule(
        **second_data,
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 4, 3, 0, tzinfo=timezone.utc
    )

    result = run_runner(task_schedule_runner)

    assert_result(
        result,
        schedules_processed=2,
        occurrences_created=2,
        tasks_generated=2,
    )


def test_runner_processes_only_requested_tenant(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_occurrence_service,
):
    requested_schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    other_schedule = runner_schedule_service.create_schedule(
        **{
            **runner_schedule_data,
            "client_id": "another_client",
            "name": "Other tenant cleaning",
        },
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 4, 3, 0, tzinfo=timezone.utc
    )

    result = run_runner(task_schedule_runner)

    assert_result(
        result,
        schedules_processed=1,
        occurrences_created=1,
        tasks_generated=1,
    )

    assert get_schedule_occurrences(
        runner_occurrence_service,
        requested_schedule,
        runner_actor_context,
    )

    assert get_schedule_occurrences(
        runner_occurrence_service,
        other_schedule,
        runner_actor_context,
    ) == []


def test_runner_uses_one_clock_value_per_run(
    task_schedule_runner,
    due_schedule,
    runner_clock,
):
    runner_clock.reset_mock()

    run_runner(task_schedule_runner)

    runner_clock.assert_called_once()


# ============================================================
# MISSED OCCURRENCES AND RECOVERY
# ============================================================

def test_runner_creates_all_missed_occurrences(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_occurrence_service,
):
    schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 6, 3, 0, tzinfo=timezone.utc
    )

    result = run_runner(task_schedule_runner)

    assert result["occurrences_created"] == 3

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 3


def test_runner_generates_only_latest_pending_occurrence(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_occurrence_service,
):
    schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 6, 3, 0, tzinfo=timezone.utc
    )

    result = run_runner(task_schedule_runner)

    assert result["tasks_generated"] == 1

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        schedule,
        runner_actor_context,
    )

    generated = [
        item for item in occurrences
        if item.status.value == "generated"
    ]

    assert len(generated) == 1

    assert generated[0].scheduled_for == datetime(
        2026, 12, 6, 2, 30, tzinfo=timezone.utc
    )


def test_runner_skips_older_pending_occurrences(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_occurrence_service,
):
    schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 6, 3, 0, tzinfo=timezone.utc
    )

    run_runner(task_schedule_runner)

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        schedule,
        runner_actor_context,
    )

    skipped = [
        item for item in occurrences
        if item.status.value == "skipped"
    ]

    assert len(skipped) == 2

    assert all(item.skip_reason for item in skipped)


def test_runner_reuses_existing_pending_occurrence(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_actor_context,
    scheduler_capability,
):
    existing = create_occurrence(
        runner_occurrence_service,
        due_schedule,
        due_schedule.next_run_at,
        scheduler_capability,
    )

    result = run_runner(task_schedule_runner)

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        due_schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 1
    assert occurrences[0].occurrence_id == existing.occurrence_id
    assert occurrences[0].status.value == "generated"

    assert result["occurrences_created"] == 0
    assert result["tasks_generated"] == 1


def test_runner_does_not_fallback_when_latest_occurrence_failed(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_occurrence_service,
    scheduler_capability,
):
    schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 6, 3, 0, tzinfo=timezone.utc
    )

    latest_time = datetime(
        2026, 12, 6, 2, 30, tzinfo=timezone.utc
    )

    latest = create_occurrence(
        runner_occurrence_service,
        schedule,
        latest_time,
        scheduler_capability,
    )

    runner_occurrence_service.mark_as_failed(
        occurrence_id=latest.occurrence_id,
        business_id="hotel",
        client_id="gardenia",
        failure_reason="Previous task-generation failure",
        scheduler_capability=scheduler_capability,
    )

    result = run_runner(task_schedule_runner)

    assert result["tasks_generated"] == 0

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        schedule,
        runner_actor_context,
    )

    latest_after = next(
        item for item in occurrences
        if item.occurrence_id == latest.occurrence_id
    )

    assert latest_after.status.value == "failed"


# ============================================================
# TASK GENERATION AND IDEMPOTENCY
# ============================================================

def test_runner_does_not_generate_duplicate_task(
    task_schedule_runner,
    due_schedule,
    runner_operational_task_service,
):
    first_result = run_runner(task_schedule_runner)

    assert first_result["tasks_generated"] == 1
    assert len(runner_operational_task_service.generated_tasks) == 1

    # The schedule has advanced, so the same execution is not due again.
    second_result = run_runner(task_schedule_runner)

    assert second_result["tasks_generated"] == 0
    assert len(runner_operational_task_service.generated_tasks) == 1


def test_runner_reconciles_existing_task_with_pending_occurrence(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_actor_context,
    runner_operational_task_service,
    scheduler_capability,
):
    occurrence = create_occurrence(
        runner_occurrence_service,
        due_schedule,
        due_schedule.next_run_at,
        scheduler_capability,
    )

    existing_task = SimpleNamespace(
        task_id=uuid4(),
        schedule_id=due_schedule.schedule_id,
        occurrence_id=occurrence.occurrence_id,
        business_id="hotel",
        client_id="gardenia",
    )

    runner_operational_task_service.generated_tasks[
        occurrence.occurrence_id
    ] = existing_task

    result = run_runner(task_schedule_runner)

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        due_schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 1
    assert occurrences[0].status.value == "generated"
    assert occurrences[0].task_id == existing_task.task_id

    assert result["tasks_generated"] == 0

    runner_operational_task_service.create_task_from_schedule.assert_not_called()


def test_runner_marks_occurrence_failed_when_task_generation_fails(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_actor_context,
    runner_operational_task_service,
):
    runner_operational_task_service.create_task_from_schedule.side_effect = (
        RuntimeError("Simulated task-generation failure")
    )

    result = run_runner(task_schedule_runner)

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        due_schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 1
    assert occurrences[0].status.value == "failed"
    assert occurrences[0].failure_reason is not None

    assert result["failures"] == 1
    assert result["tasks_generated"] == 0


def test_runner_continues_after_one_schedule_generation_fails(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_operational_task_service,
):
    first_schedule = runner_schedule_service.create_schedule(
        **runner_schedule_data,
        actor_context=runner_actor_context,
    )

    second_schedule = runner_schedule_service.create_schedule(
        **{
            **runner_schedule_data,
            "name": "Second daily cleaning",
            "department_id": uuid4(),
        },
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 4, 3, 0, tzinfo=timezone.utc
    )

    original_create = (
        runner_operational_task_service.create_task_from_schedule.side_effect
    )

    def create_with_one_failure(
        *,
        schedule_id,
        occurrence_id,
        business_id,
        client_id,
        scheduler_capability,
    ):
        if schedule_id == first_schedule.schedule_id:
            raise RuntimeError("Simulated first schedule failure")

        return original_create(
            schedule_id=schedule_id,
            occurrence_id=occurrence_id,
            business_id=business_id,
            client_id=client_id,
            scheduler_capability=scheduler_capability,
        )

    runner_operational_task_service.create_task_from_schedule.side_effect = (
        create_with_one_failure
    )

    result = run_runner(task_schedule_runner)

    assert result["schedules_processed"] == 2
    assert result["failures"] == 1
    assert result["tasks_generated"] == 1

    generated_schedule_ids = {
        task.schedule_id
        for task in runner_operational_task_service.generated_tasks.values()
    }

    assert first_schedule.schedule_id not in generated_schedule_ids
    assert second_schedule.schedule_id in generated_schedule_ids


def test_runner_does_not_mark_occurrence_failed_if_generated_update_fails(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_operational_task_service,
):
    runner_occurrence_service.mark_as_generated = Mock(
        side_effect=RuntimeError("Simulated occurrence update failure")
    )

    result = run_runner(task_schedule_runner)

    # Task creation succeeded before occurrence persistence failed.
    assert len(runner_operational_task_service.generated_tasks) == 1

    assert result["tasks_generated"] == 0
    assert result["failures"] == 1


# ============================================================
# SCHEDULE ADVANCEMENT
# ============================================================

def test_runner_advances_schedule_after_successful_processing(
    task_schedule_runner,
    due_schedule,
    runner_schedule_repository,
):
    result = run_runner(task_schedule_runner)

    updated_schedule = runner_schedule_repository.get_by_id(
        due_schedule.schedule_id,
        "hotel",
        "gardenia",
    )

    assert result["tasks_generated"] == 1

    assert updated_schedule.next_run_at == datetime(
        2026, 12, 5, 2, 30, tzinfo=timezone.utc
    )


def test_runner_advances_schedule_after_generation_failure(
    task_schedule_runner,
    due_schedule,
    runner_schedule_repository,
    runner_operational_task_service,
):
    runner_operational_task_service.create_task_from_schedule.side_effect = (
        RuntimeError("Simulated task-generation failure")
    )

    run_runner(task_schedule_runner)

    updated_schedule = runner_schedule_repository.get_by_id(
        due_schedule.schedule_id,
        "hotel",
        "gardenia",
    )

    assert updated_schedule.next_run_at == datetime(
        2026, 12, 5, 2, 30, tzinfo=timezone.utc
    )


def test_runner_sets_next_run_at_none_when_schedule_is_exhausted(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    runner_clock,
    runner_schedule_repository,
):
    schedule = runner_schedule_service.create_schedule(
        **{
            **runner_schedule_data,
            "start_date": date(2026, 12, 4),
            "end_date": date(2026, 12, 4),
        },
        actor_context=runner_actor_context,
    )

    runner_clock.return_value = datetime(
        2026, 12, 4, 3, 0, tzinfo=timezone.utc
    )

    run_runner(task_schedule_runner)

    updated_schedule = runner_schedule_repository.get_by_id(
        schedule.schedule_id,
        "hotel",
        "gardenia",
    )

    assert updated_schedule.next_run_at is None
    assert updated_schedule.is_active is True


# ============================================================
# INPUT VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "business_id, client_id",
    [
        ("", "gardenia"),
        ("   ", "gardenia"),
        ("hotel", ""),
        ("hotel", "   "),
    ],
)
def test_runner_rejects_invalid_tenant_identifiers(
    task_schedule_runner,
    business_id,
    client_id,
):
    with pytest.raises(ValueError):
        run_runner(
            task_schedule_runner,
            business_id=business_id,
            client_id=client_id,
        )




def test_runner_returns_zero_when_no_runnable_tenants(
    task_schedule_runner,
):
    result = task_schedule_runner.run_all_due_schedules()

    assert result == {
        "tenants_discovered": 0,
        "tenants_processed": 0,
        "schedules_processed": 0,
        "occurrences_created": 0,
        "tasks_generated": 0,
        "occurrences_skipped": 0,
        "failures": 0,
    }




def test_runner_discovers_and_processes_one_tenant(
    task_schedule_runner,
    due_schedule,
    runner_occurrence_service,
    runner_actor_context,
):
    result = task_schedule_runner.run_all_due_schedules()

    assert result == {
        "tenants_discovered": 1,
        "tenants_processed": 1,
        "schedules_processed": 1,
        "occurrences_created": 1,
        "tasks_generated": 1,
        "occurrences_skipped": 0,
        "failures": 0,
    }

    occurrences = get_schedule_occurrences(
        runner_occurrence_service,
        due_schedule,
        runner_actor_context,
    )

    assert len(occurrences) == 1
    assert occurrences[0].status.value == "generated"
    assert occurrences[0].task_id is not None




def test_runner_processes_multiple_tenants_and_aggregates_results(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    monkeypatch,
):
    # Create schedules belonging to two different tenants.
    create_tenant_schedule(
        runner_schedule_service,
        runner_schedule_data,
        runner_actor_context,
        business_id="hotel_a",
        client_id="client_a",
    )

    create_tenant_schedule(
        runner_schedule_service,
        runner_schedule_data,
        runner_actor_context,
        business_id="hotel_b",
        client_id="client_b",
    )

    tenant_results = {
        ("hotel_a", "client_a"): {
            "schedules_processed": 2,
            "occurrences_created": 3,
            "tasks_generated": 2,
            "occurrences_skipped": 1,
            "failures": 1,
        },
        ("hotel_b", "client_b"): {
            "schedules_processed": 1,
            "occurrences_created": 1,
            "tasks_generated": 1,
            "occurrences_skipped": 0,
            "failures": 0,
        },
    }

    processed_tenants = []

    def fake_run_due_schedules(*, business_id, client_id):
        processed_tenants.append((business_id, client_id))

        return tenant_results[(business_id, client_id)]

    monkeypatch.setattr(
        task_schedule_runner,
        "run_due_schedules",
        fake_run_due_schedules,
    )

    result = task_schedule_runner.run_all_due_schedules()

    assert set(processed_tenants) == {
        ("hotel_a", "client_a"),
        ("hotel_b", "client_b"),
    }

    assert result == {
        "tenants_discovered": 2,
        "tenants_processed": 2,
        "schedules_processed": 3,
        "occurrences_created": 4,
        "tasks_generated": 3,
        "occurrences_skipped": 1,
        "failures": 1,
    }



def test_runner_continues_when_one_tenant_raises_exception(
    task_schedule_runner,
    runner_schedule_service,
    runner_schedule_data,
    runner_actor_context,
    monkeypatch,
):
    create_tenant_schedule(
        runner_schedule_service,
        runner_schedule_data,
        runner_actor_context,
        business_id="hotel_a",
        client_id="client_a",
    )

    create_tenant_schedule(
        runner_schedule_service,
        runner_schedule_data,
        runner_actor_context,
        business_id="hotel_b",
        client_id="client_b",
    )

    processed_tenants = []

    def fake_run_due_schedules(*, business_id, client_id):
        processed_tenants.append((business_id, client_id))

        if business_id == "hotel_a":
            raise RuntimeError("Simulated tenant processing failure")

        return {
            "schedules_processed": 1,
            "occurrences_created": 1,
            "tasks_generated": 1,
            "occurrences_skipped": 0,
            "failures": 0,
        }

    monkeypatch.setattr(
        task_schedule_runner,
        "run_due_schedules",
        fake_run_due_schedules,
    )

    result = task_schedule_runner.run_all_due_schedules()

    assert set(processed_tenants) == {
        ("hotel_a", "client_a"),
        ("hotel_b", "client_b"),
    }

    assert result == {
        "tenants_discovered": 2,
        "tenants_processed": 1,
        "schedules_processed": 1,
        "occurrences_created": 1,
        "tasks_generated": 1,
        "occurrences_skipped": 0,
        "failures": 1,
    }