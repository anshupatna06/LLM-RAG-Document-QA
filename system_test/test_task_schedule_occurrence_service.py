# from datetime import datetime, timezone, timedelta
# from uuid import uuid4
# from unittest.mock import Mock
from agent.task_schedule_occurrence_repository import (
    InMemoryTaskScheduleOccurrenceRepository,
    DuplicateOccurrenceError,
)

# import pytest
# from agent.actor_context import ActorContext
# from agent.activity_logs import (
#     ActivityActorType,
#     ActivityCategory,
# )
# from agent.authorization_service import AuthorizationError

# from agent.staff import StaffRole
# from agent.permissions import Permission
# from agent.task_schedule_occurrence_authorization_policy import (
#     TaskScheduleOccurrenceAuthorizationPolicy,
# )

# from agent.task_schedule_occurrences import (
#     TaskScheduleOccurrenceRecord,
#     TaskScheduleOccurrenceStatus,
# )
# from agent.task_schedule_occurrence_service import (
#     TaskScheduleOccurrenceService,
# )
# from agent.activity_log_service import ActivityLogService
# from agent.activity_log_repository import (
#     InMemoryActivityLogRepository,
# )
# from agent.scheduler_capability import SchedulerCapability

# @pytest.fixture
# def activity_log_repository():
#     return InMemoryActivityLogRepository()


# @pytest.fixture
# def activity_log_service(activity_log_repository):
#     return ActivityLogService(activity_log_repository)


# @pytest.fixture
# def scheduler_capability():
#     return SchedulerCapability()


# @pytest.fixture
# def repository():
#     from agent.task_schedule_occurrence_repository import (
#         InMemoryTaskScheduleOccurrenceRepository,
#     )
#     return InMemoryTaskScheduleOccurrenceRepository()


# @pytest.fixture
# def fixed_now():
#     return datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)


# @pytest.fixture
# def clock(fixed_now):
#     return Mock(return_value=fixed_now)



# @pytest.fixture
# def actor_context():
#     return ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )


# @pytest.fixture
# def staff_actor_context():
#     return ActorContext(
#         actor_type=ActivityActorType.STAFF,
#         actor_id="staff-101",
#         staff_id="staff-101",
#         user_id="user-101",
#         business_id="hotel",
#         client_id="gardenia",
#         staff_role=StaffRole.FRONT_OFFICE_MANAGER,
#     )


# @pytest.fixture
# def authorization_policy():
#     return Mock(spec=TaskScheduleOccurrenceAuthorizationPolicy)




# @pytest.fixture
# def service(repository, clock, activity_log_service,scheduler_capability, authorization_policy):
#     return TaskScheduleOccurrenceService(
#         repository=repository,
#         clock=clock,
#         activity_log_service=activity_log_service,
#         scheduler_capability=scheduler_capability,
#         authorization_policy=authorization_policy
#     )


# @pytest.fixture
# def occurrence_data():
#     now = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)

#     return {
#         "business_id": "hotel",
#         "client_id": "gardenia",
#         "schedule_id": uuid4(),
#         "scheduled_for": datetime(
#             2026, 12, 4, 2, 30, tzinfo=timezone.utc
#         ),
#     }


# @pytest.fixture
# def occurrence(service, occurrence_data, scheduler_capability):
#     return service.create_occurrence(**occurrence_data, scheduler_capability=scheduler_capability)

# # def test_create_occurrence(
# #     service,
# #     occurrence_data,
# #     scheduler_capability,
# # ):
# #     result = service.create_occurrence(
# #         **occurrence_data,
# #         scheduler_capability=scheduler_capability,
# #     )



# # def test_create_occurrence(service, occurrence_data):
# #     result = service.create_occurrence(**occurrence_data)

# #     assert result.status == TaskScheduleOccurrenceStatus.PENDING
# #     assert result.attempt_count == 0
# #     assert result.task_id is None


# def test_create_occurrence(
#     service,
#     occurrence_data,
#     scheduler_capability,
# ):
#     result = service.create_occurrence(
#         **occurrence_data,
#         scheduler_capability=scheduler_capability,
#     )

#     assert result.status == TaskScheduleOccurrenceStatus.PENDING
#     assert result.attempt_count == 0
#     assert result.task_id is None


# def test_create_occurrence_rejects_duplicate_execution(
#     service, occurrence_data
# ):
#     service.create_occurrence(**occurrence_data)

#     with pytest.raises(ValueError):
#         service.create_occurrence(**occurrence_data)


# def test_same_schedule_allows_different_execution_times(
#     service, occurrence_data
# ):
#     first = service.create_occurrence(**occurrence_data)

#     second_data = {
#         **occurrence_data,
#         "scheduled_for": datetime(
#             2026, 12, 5, 2, 30, tzinfo=timezone.utc
#         ),
#     }

#     second = service.create_occurrence(**second_data)

#     assert first.occurrence_id != second.occurrence_id


# def test_get_occurrence(service, occurrence):
#     result = service.get_occurrence(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#     )

#     assert result == occurrence


# def test_get_occurrence_rejects_cross_tenant_access(
#     service, occurrence
# ):
#     with pytest.raises(ValueError):
#         service.get_occurrence(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             "another_client",
#         )


# def test_get_occurrence_rejects_unknown_id(service):
#     with pytest.raises(ValueError):
#         service.get_occurrence(uuid4(), "hotel", "gardenia")


# def test_get_occurrence_by_schedule_and_time(
#     service, occurrence_data
# ):
#     occurrence = service.create_occurrence(**occurrence_data)

#     result = service.get_occurrence_by_schedule_and_time(
#         occurrence.schedule_id,
#         occurrence.scheduled_for,
#         occurrence.business_id,
#         occurrence.client_id,
#     )

#     assert result == occurrence



# def test_list_occurrences_by_tenant(service, occurrence_data):
#     first = service.create_occurrence(**occurrence_data)

#     another_data = {
#         **occurrence_data,
#         "schedule_id": uuid4(),
#     }
#     second = service.create_occurrence(**another_data)

#     result = service.list_occurrences(
#         business_id="hotel",
#         client_id="gardenia",
#     )

#     assert len(result) == 2
#     assert first in result
#     assert second in result


# def test_list_occurrences_by_schedule(service, occurrence_data):
#     service.create_occurrence(**occurrence_data)

#     another_data = {
#         **occurrence_data,
#         "schedule_id": uuid4(),
#     }
#     service.create_occurrence(**another_data)

#     result = service.list_occurrences(
#         business_id="hotel",
#         client_id="gardenia",
#         schedule_id=occurrence_data["schedule_id"],
#     )

#     assert len(result) == 1
#     assert result[0].schedule_id == occurrence_data["schedule_id"]


# def test_list_occurrences_by_status(service, occurrence):
#     result = service.list_occurrences(
#         business_id="hotel",
#         client_id="gardenia",
#         status=TaskScheduleOccurrenceStatus.PENDING,
#     )

#     assert result == [occurrence]




# def test_mark_as_generated(service, occurrence, actor_context):
#     task_id = uuid4()

#     result = service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         task_id,
#         actor_context=actor_context
#     )

#     assert result.status == TaskScheduleOccurrenceStatus.GENERATED
#     assert result.task_id == task_id
#     assert result.generated_at is not None
#     assert result.attempt_count == 1
#     assert result.last_attempt_at == result.generated_at


# def test_cannot_generate_occurrence_twice(service, occurrence, actor_context):
#     service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         uuid4(),
#         actor_context=actor_context
#     )

#     with pytest.raises(ValueError):
#         service.mark_as_generated(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             uuid4(),
#             actor_context=actor_context
#         )


# def test_generated_occurrence_cannot_be_generated_again(
#     service, occurrence, actor_context
# ):
#     task_id = uuid4()

#     generated = service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         task_id,
#         actor_context=actor_context
#     )

#     assert generated.task_id == task_id



# def test_mark_as_failed(service, occurrence, actor_context):
#     result = service.mark_as_failed(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Operational task creation failed",
#         actor_context=actor_context
#     )

#     assert result.status == TaskScheduleOccurrenceStatus.FAILED
#     assert result.attempt_count == 1
#     assert result.failure_reason == "Operational task creation failed"
#     assert result.last_attempt_at is not None


# def test_failed_occurrence_can_be_retried(service, occurrence, actor_context):
#     failed = service.mark_as_failed(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Temporary database error",
#         actor_context=actor_context
#     )

#     retried = service.retry_occurrence(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         actor_context=actor_context
#     )

#     assert retried.status == TaskScheduleOccurrenceStatus.PENDING
#     assert retried.occurrence_id == failed.occurrence_id
#     assert retried.schedule_id == failed.schedule_id
#     assert retried.scheduled_for == failed.scheduled_for
#     assert retried.attempt_count == 1


# def test_retry_preserves_previous_failure_reason(
#     service, occurrence, actor_context
# ):
#     failed = service.mark_as_failed(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Temporary database error",
#         actor_context=actor_context
#     )

#     retried = service.retry_occurrence(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         actor_context=actor_context
#     )

#     assert retried.failure_reason == failed.failure_reason


# def test_retry_does_not_increment_attempt_count(
#     service, occurrence, actor_context
# ):
#     service.mark_as_failed(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Generation failed",
#         actor_context=actor_context
#     )

#     retried = service.retry_occurrence(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         actor_context=actor_context
#     )

#     assert retried.attempt_count == 1


# def test_retry_rejects_pending_occurrence(service, occurrence, actor_context):
#     with pytest.raises(ValueError):
#         service.retry_occurrence(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             actor_context=actor_context
#         )


# def test_retry_rejects_generated_occurrence(service, occurrence, actor_context):
#     service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         uuid4(),
#         actor_context=actor_context
#     )

#     with pytest.raises(ValueError):
#         service.retry_occurrence(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             actor_context=actor_context
#         )


# def test_retry_rejects_skipped_occurrence(service, occurrence, actor_context, scheduler_capability):
#     service.mark_as_skipped(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Schedule disabled",
#         scheduler_capability=scheduler_capability
#     )

#     with pytest.raises(ValueError):
#         service.retry_occurrence(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             actor_context=actor_context
#         )



# def test_failed_occurrence_can_be_retried_and_generated(
#     service, occurrence, actor_context, scheduler_capability
# ):
#     failed = service.mark_as_failed(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Temporary database error",
#         scheduler_capability=scheduler_capability
#     )

#     retried = service.retry_occurrence(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         actor_context=actor_context
#     )

#     task_id = uuid4()

#     generated = service.mark_as_generated(
#         retried.occurrence_id,
#         retried.business_id,
#         retried.client_id,
#         task_id,
#         scheduler_capability=scheduler_capability
#     )

#     assert generated.occurrence_id == failed.occurrence_id
#     assert generated.status == TaskScheduleOccurrenceStatus.GENERATED
#     assert generated.attempt_count == 2
#     assert generated.task_id == task_id
#     assert generated.failure_reason is None



# def test_mark_as_skipped(service, occurrence, scheduler_capability):
#     result = service.mark_as_skipped(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Schedule was disabled",
#         scheduler_capability=scheduler_capability
#     )

#     assert result.status == TaskScheduleOccurrenceStatus.SKIPPED
#     assert result.skip_reason == "Schedule was disabled"
#     assert result.task_id is None


# def test_cannot_skip_generated_occurrence(service, occurrence, scheduler_capability):
#     service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         uuid4(),
#         scheduler_capability=scheduler_capability
#     )

#     with pytest.raises(ValueError):
#         service.mark_as_skipped(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             "Schedule disabled",
#             scheduler_capability=scheduler_capability
#         )


# def test_cannot_fail_generated_occurrence(service, occurrence, scheduler_capability):
#     service.mark_as_generated(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         uuid4(),
#         scheduler_capability=scheduler_capability
#     )

#     with pytest.raises(ValueError):
#         service.mark_as_failed(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             "Generation failed",
#             scheduler_capability=scheduler_capability
#         )


# def test_cannot_fail_skipped_occurrence(service, occurrence, scheduler_capability):
#     service.mark_as_skipped(
#         occurrence.occurrence_id,
#         occurrence.business_id,
#         occurrence.client_id,
#         "Schedule disabled",
#         scheduler_capability=scheduler_capability
#     )

#     with pytest.raises(ValueError):
#         service.mark_as_failed(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             "Generation failed",
#             scheduler_capability=scheduler_capability
#         )


# def test_failure_reason_cannot_be_empty(service, occurrence, scheduler_capability):
#     with pytest.raises(ValueError):
#         service.mark_as_failed(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             "   ",
#             scheduler_capability=scheduler_capability
#         )


# def test_skip_reason_cannot_be_empty(service, occurrence, scheduler_capability):
#     with pytest.raises(ValueError):
#         service.mark_as_skipped(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             occurrence.client_id,
#             "   ",
#             scheduler_capability=scheduler_capability
#         )


# def test_mark_as_failed_rejects_cross_tenant_access(
#     service, occurrence, scheduler_capability
# ):
#     with pytest.raises(ValueError):
#         service.mark_as_failed(
#             occurrence.occurrence_id,
#             occurrence.business_id,
#             "another_client",
#             "Generation failed",
#             scheduler_capability=scheduler_capability
#         )


# def test_mark_as_generated_rejects_unknown_occurrence(service, actor_context, scheduler_capability):
#     with pytest.raises(ValueError):
#         service.mark_as_generated(
#             uuid4(),
#             "hotel",
#             "gardenia",
#             uuid4(),
#             scheduler_capability=scheduler_capability
#         )


# def test_retry_rejects_unknown_occurrence(service, actor_context):
#     with pytest.raises(ValueError):
#         service.retry_occurrence(
#             uuid4(),
#             "hotel",
#             "gardenia",
#             actor_context=actor_context
#         )








# # ---------------------------------------------------------
# # GET OCCURRENCE AUTHORIZATION
# # ---------------------------------------------------------


# def test_get_occurrence_authorizes_before_retrieval(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
# ):
#     result = service.get_occurrence(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#         actor_context=staff_actor_context,
#     )

#     assert result == occurrence

#     authorization_policy.authorize_occurrence_action.assert_called_once_with(
#         actor=staff_actor_context,
#         permission=Permission.TASK_SCHEDULE_VIEW,
#         business_id="hotel",
#         client_id="gardenia",
#         target_occurrence_id=occurrence.occurrence_id,
#     )


# def test_get_occurrence_does_not_retrieve_when_authorization_fails(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
#     repository,
# ):
#     authorization_policy.authorize_occurrence_action.side_effect = (
#         AuthorizationError()
#     )

#     repository.get_by_id = Mock(wraps=repository.get_by_id)

#     with pytest.raises(AuthorizationError):
#         service.get_occurrence(
#             occurrence_id=occurrence.occurrence_id,
#             business_id="hotel",
#             client_id="gardenia",
#             actor_context=staff_actor_context,
#         )



#     # The service must not proceed to its repository lookup.
#     repository.get_by_id.assert_not_called()


# # ---------------------------------------------------------
# # LIST OCCURRENCES AUTHORIZATION
# # ---------------------------------------------------------


# def test_list_occurrences_authorizes_collection(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
# ):
#     result = service.list_occurrences(
#         business_id="hotel",
#         client_id="gardenia",
#         actor_context=staff_actor_context,
#     )

#     assert occurrence in result

#     authorization_policy.authorize_occurrence_collection.assert_called_once_with(
#         actor=staff_actor_context,
#         business_id="hotel",
#         client_id="gardenia",
#     )


# def test_list_occurrences_does_not_retrieve_when_authorization_fails(
#     service,
#     staff_actor_context,
#     authorization_policy,
#     repository,
# ):
#     authorization_policy.authorize_occurrence_collection.side_effect = (
#         AuthorizationError()
#     )

#     repository.list_by_tenant = Mock(wraps=repository.list_by_tenant)

#     with pytest.raises(AuthorizationError):
#         service.list_occurrences(
#             business_id="hotel",
#             client_id="gardenia",
#             actor_context=staff_actor_context,
#         )

#     repository.list_by_tenant.assert_not_called()


# # ---------------------------------------------------------
# # RETRY OCCURRENCE AUTHORIZATION
# # ---------------------------------------------------------


# def test_retry_occurrence_authorizes_with_dedicated_permission(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
# ):
#     # Arrange: make the occurrence eligible for retry.
#     service.mark_as_failed(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#         failure_reason="Task generation failed",
#         scheduler_capability=service._scheduler_capability,
#     )

#     authorization_policy.authorize_occurrence_action.reset_mock()

#     # Act
#     result = service.retry_occurrence(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#         actor_context=staff_actor_context,
#     )

#     # Assert
#     assert result.status == TaskScheduleOccurrenceStatus.PENDING
#     assert result.task_id is None
#     assert result.generated_at is None
#     assert result.failure_reason is None

#     authorization_policy.authorize_occurrence_action.assert_called_once_with(
#         actor=staff_actor_context,
#         permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
#         business_id="hotel",
#         client_id="gardenia",
#         target_occurrence_id=occurrence.occurrence_id,
#     )


# def test_retry_occurrence_does_not_modify_when_authorization_fails(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
#     repository,
# ):
#     service.mark_as_failed(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#         failure_reason="Task generation failed",
#         scheduler_capability=service._scheduler_capability,
#     )

#     failed_occurrence = repository.get_by_id(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#     )

#     authorization_policy.authorize_occurrence_action.side_effect = (
#         AuthorizationError()
#     )

#     with pytest.raises(AuthorizationError):
#         service.retry_occurrence(
#             occurrence_id=occurrence.occurrence_id,
#             business_id="hotel",
#             client_id="gardenia",
#             actor_context=staff_actor_context,
#         )

#     unchanged_occurrence = repository.get_by_id(
#         occurrence_id=occurrence.occurrence_id,
#         business_id="hotel",
#         client_id="gardenia",
#     )

#     assert unchanged_occurrence == failed_occurrence
#     assert unchanged_occurrence.status == TaskScheduleOccurrenceStatus.FAILED


# # ---------------------------------------------------------
# # RETRY STATE VALIDATION
# # ---------------------------------------------------------


# def test_retry_non_failed_occurrence_rejected(
#     service,
#     occurrence,
#     staff_actor_context,
#     authorization_policy,
# ):
#     with pytest.raises(ValueError):
#         service.retry_occurrence(
#             occurrence_id=occurrence.occurrence_id,
#             business_id="hotel",
#             client_id="gardenia",
#             actor_context=staff_actor_context,
#         )

#     authorization_policy.authorize_occurrence_action.assert_called_once_with(
#         actor=staff_actor_context,
#         permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
#         business_id="hotel",
#         client_id="gardenia",
#         target_occurrence_id=occurrence.occurrence_id,
#     )



from datetime import datetime, timezone, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission
from agent.scheduler_capability import SchedulerCapability
from agent.staff import StaffRole
from agent.task_schedule_occurrence_authorization_policy import (
    TaskScheduleOccurrenceAuthorizationPolicy,
)
from agent.task_schedule_occurrence_repository import (
    InMemoryTaskScheduleOccurrenceRepository,
)
from agent.task_schedule_occurrence_service import (
    TaskScheduleOccurrenceService,
)
from agent.task_schedule_occurrences import (
    TaskScheduleOccurrenceStatus,
)


# ---------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------

@pytest.fixture
def fixed_now():
    return datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def clock(fixed_now):
    return Mock(return_value=fixed_now)


@pytest.fixture
def repository():
    return InMemoryTaskScheduleOccurrenceRepository()


@pytest.fixture
def activity_log_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_log_repository):
    return ActivityLogService(activity_log_repository)


@pytest.fixture
def scheduler_capability():
    return SchedulerCapability()


@pytest.fixture
def authorization_policy():
    return Mock(spec=TaskScheduleOccurrenceAuthorizationPolicy)


@pytest.fixture
def service(
    repository,
    activity_log_service,
    scheduler_capability,
    authorization_policy,
    clock,
):
    return TaskScheduleOccurrenceService(
        repository=repository,
        activity_log_service=activity_log_service,
        scheduler_capability=scheduler_capability,
        authorization_policy=authorization_policy,
        clock=clock,
    )


@pytest.fixture
def staff_actor_context():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-101",
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )


@pytest.fixture
def occurrence_data():
    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "schedule_id": uuid4(),
        "scheduled_for": datetime(
            2026, 12, 4, 2, 30, tzinfo=timezone.utc
        ),
    }


@pytest.fixture
def occurrence(service, occurrence_data, scheduler_capability):
    return service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )


# ---------------------------------------------------------
# CREATE
# ---------------------------------------------------------

def test_create_occurrence(
    service,
    occurrence_data,
    scheduler_capability,
    fixed_now,
):
    result = service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )

    assert result.status == TaskScheduleOccurrenceStatus.PENDING
    assert result.attempt_count == 0
    assert result.task_id is None
    assert result.generated_at is None
    assert result.failure_reason is None
    assert result.skip_reason is None
    assert result.created_at == fixed_now
    assert result.updated_at == fixed_now


def test_create_occurrence_rejects_invalid_scheduler_capability(
    service,
    occurrence_data,
):
    with pytest.raises(PermissionError):
        service.create_occurrence(
            **occurrence_data,
            scheduler_capability=SchedulerCapability(),
        )


def test_create_occurrence_rejects_duplicate_execution(
    service,
    occurrence_data,
    scheduler_capability,
):
    service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(DuplicateOccurrenceError):
        service.create_occurrence(
            **occurrence_data,
            scheduler_capability=scheduler_capability,
        )

def test_same_schedule_allows_different_execution_times(
    service,
    occurrence_data,
    scheduler_capability,
):
    first = service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )

    second_data = {
        **occurrence_data,
        "scheduled_for": occurrence_data["scheduled_for"]
        + timedelta(days=1),
    }

    second = service.create_occurrence(
        **second_data,
        scheduler_capability=scheduler_capability,
    )

    assert first.occurrence_id != second.occurrence_id
    assert first.schedule_id == second.schedule_id
    assert first.scheduled_for != second.scheduled_for


# ---------------------------------------------------------
# RETRIEVE
# ---------------------------------------------------------

def test_get_occurrence(
    service,
    occurrence,
    staff_actor_context,
):
    result = service.get_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    assert result == occurrence


def test_get_occurrence_authorizes_before_retrieval(
    service,
    occurrence,
    staff_actor_context,
    authorization_policy,
):
    service.get_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    authorization_policy.authorize_occurrence_action.assert_called_once_with(
        actor=staff_actor_context,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id=occurrence.business_id,
        client_id=occurrence.client_id,
        target_occurrence_id=occurrence.occurrence_id,
    )


def test_get_occurrence_does_not_retrieve_when_authorization_fails(
    service,
    occurrence,
    staff_actor_context,
    authorization_policy,
    repository,
):
    authorization_policy.authorize_occurrence_action.side_effect = (
        AuthorizationError()
    )

    repository.get_by_id = Mock(wraps=repository.get_by_id)

    with pytest.raises(AuthorizationError):
        service.get_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            actor_context=staff_actor_context,
        )

    repository.get_by_id.assert_not_called()


def test_get_occurrence_rejects_unknown_id(
    service,
    staff_actor_context,
):
    with pytest.raises(ValueError):
        service.get_occurrence(
            uuid4(),
            "hotel",
            "gardenia",
            actor_context=staff_actor_context,
        )


def test_get_occurrence_rejects_cross_tenant_access(
    service,
    occurrence,
    staff_actor_context,
):
    with pytest.raises(ValueError):
        service.get_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            "another_client",
            actor_context=staff_actor_context,
        )


def test_get_occurrence_by_schedule_and_time(
    service,
    occurrence,
    scheduler_capability,
):
    result = service.get_occurrence_by_schedule_and_time(
        occurrence.schedule_id,
        occurrence.scheduled_for,
        occurrence.business_id,
        occurrence.client_id,
        scheduler_capability,
    )

    assert result == occurrence


def test_get_occurrence_by_schedule_and_time_requires_capability(
    service,
    occurrence,
):
    with pytest.raises(PermissionError):
        service.get_occurrence_by_schedule_and_time(
            occurrence.schedule_id,
            occurrence.scheduled_for,
            occurrence.business_id,
            occurrence.client_id,
            SchedulerCapability(),
        )


# ---------------------------------------------------------
# LIST
# ---------------------------------------------------------

def test_list_occurrences_by_tenant(
    service,
    occurrence_data,
    scheduler_capability,
    staff_actor_context,
):
    first = service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )

    second = service.create_occurrence(
        **{
            **occurrence_data,
            "schedule_id": uuid4(),
        },
        scheduler_capability=scheduler_capability,
    )

    result = service.list_occurrences(
        business_id="hotel",
        client_id="gardenia",
        actor_context=staff_actor_context,
    )

    assert len(result) == 2
    assert first in result
    assert second in result


def test_list_occurrences_filters_by_schedule(
    service,
    occurrence_data,
    scheduler_capability,
    staff_actor_context,
):
    service.create_occurrence(
        **occurrence_data,
        scheduler_capability=scheduler_capability,
    )

    service.create_occurrence(
        **{
            **occurrence_data,
            "schedule_id": uuid4(),
        },
        scheduler_capability=scheduler_capability,
    )

    result = service.list_occurrences(
        business_id="hotel",
        client_id="gardenia",
        schedule_id=occurrence_data["schedule_id"],
        actor_context=staff_actor_context,
    )

    assert len(result) == 1
    assert result[0].schedule_id == occurrence_data["schedule_id"]


def test_list_occurrences_filters_by_status(
    service,
    occurrence,
    staff_actor_context,
):
    result = service.list_occurrences(
        business_id="hotel",
        client_id="gardenia",
        status=TaskScheduleOccurrenceStatus.PENDING,
        actor_context=staff_actor_context,
    )

    assert result == [occurrence]


def test_list_occurrences_authorizes_collection(
    service,
    occurrence,
    staff_actor_context,
    authorization_policy,
):
    service.list_occurrences(
        business_id="hotel",
        client_id="gardenia",
        actor_context=staff_actor_context,
    )

    authorization_policy.authorize_occurrence_collection.assert_called_once_with(
        actor=staff_actor_context,
        business_id="hotel",
        client_id="gardenia",
    )


def test_list_occurrences_does_not_query_when_authorization_fails(
    service,
    staff_actor_context,
    authorization_policy,
    repository,
):
    authorization_policy.authorize_occurrence_collection.side_effect = (
        AuthorizationError()
    )

    repository.list_by_tenant = Mock(wraps=repository.list_by_tenant)

    with pytest.raises(AuthorizationError):
        service.list_occurrences(
            business_id="hotel",
            client_id="gardenia",
            actor_context=staff_actor_context,
        )

    repository.list_by_tenant.assert_not_called()


# ---------------------------------------------------------
# MARK AS GENERATED
# ---------------------------------------------------------

def test_mark_as_generated(
    service,
    occurrence,
    scheduler_capability,
    fixed_now,
):
    task_id = uuid4()

    result = service.mark_as_generated(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        task_id,
        scheduler_capability=scheduler_capability,
    )

    assert result.status == TaskScheduleOccurrenceStatus.GENERATED
    assert result.task_id == task_id
    assert result.generated_at == fixed_now
    assert result.last_attempt_at == fixed_now
    assert result.attempt_count == 1
    assert result.failure_reason is None
    assert result.skip_reason is None


def test_mark_as_generated_requires_scheduler_capability(
    service,
    occurrence,
):
    with pytest.raises(PermissionError):
        service.mark_as_generated(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            uuid4(),
            scheduler_capability=SchedulerCapability(),
        )


def test_cannot_generate_occurrence_twice(
    service,
    occurrence,
    scheduler_capability,
):
    service.mark_as_generated(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        uuid4(),
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.mark_as_generated(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            uuid4(),
            scheduler_capability=scheduler_capability,
        )


def test_mark_as_generated_rejects_unknown_occurrence(
    service,
    scheduler_capability,
):
    with pytest.raises(ValueError):
        service.mark_as_generated(
            uuid4(),
            "hotel",
            "gardenia",
            uuid4(),
            scheduler_capability=scheduler_capability,
        )


# ---------------------------------------------------------
# MARK AS FAILED
# ---------------------------------------------------------

def test_mark_as_failed(
    service,
    occurrence,
    scheduler_capability,
    fixed_now,
):
    result = service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Operational task creation failed",
        scheduler_capability=scheduler_capability,
    )

    assert result.status == TaskScheduleOccurrenceStatus.FAILED
    assert result.attempt_count == 1
    assert result.failure_reason == "Operational task creation failed"
    assert result.last_attempt_at == fixed_now
    assert result.task_id is None
    assert result.generated_at is None


def test_mark_as_failed_strips_reason(
    service,
    occurrence,
    scheduler_capability,
):
    result = service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "  Temporary database error  ",
        scheduler_capability=scheduler_capability,
    )

    assert result.failure_reason == "Temporary database error"


def test_failure_reason_cannot_be_empty(
    service,
    occurrence,
    scheduler_capability,
):
    with pytest.raises(ValueError):
        service.mark_as_failed(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "   ",
            scheduler_capability=scheduler_capability,
        )


def test_cannot_fail_generated_occurrence(
    service,
    occurrence,
    scheduler_capability,
):
    service.mark_as_generated(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        uuid4(),
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.mark_as_failed(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "Generation failed",
            scheduler_capability=scheduler_capability,
        )


def test_cannot_fail_skipped_occurrence(
    service,
    occurrence,
    scheduler_capability,
):
    service.mark_as_skipped(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Schedule disabled",
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.mark_as_failed(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "Generation failed",
            scheduler_capability=scheduler_capability,
        )


def test_mark_as_failed_rejects_cross_tenant_access(
    service,
    occurrence,
    scheduler_capability,
):
    with pytest.raises(ValueError):
        service.mark_as_failed(
            occurrence.occurrence_id,
            occurrence.business_id,
            "another_client",
            "Generation failed",
            scheduler_capability=scheduler_capability,
        )


# ---------------------------------------------------------
# RETRY
# ---------------------------------------------------------

def test_failed_occurrence_can_be_retried(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
):
    failed = service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Temporary database error",
        scheduler_capability=scheduler_capability,
    )

    retried = service.retry_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    assert retried.status == TaskScheduleOccurrenceStatus.PENDING
    assert retried.occurrence_id == failed.occurrence_id
    assert retried.schedule_id == failed.schedule_id
    assert retried.scheduled_for == failed.scheduled_for
    assert retried.attempt_count == failed.attempt_count
    assert retried.last_attempt_at == failed.last_attempt_at
    assert retried.failure_reason is None
    assert retried.task_id is None
    assert retried.generated_at is None


def test_retry_does_not_increment_attempt_count(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
):
    service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Generation failed",
        scheduler_capability=scheduler_capability,
    )

    retried = service.retry_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    assert retried.attempt_count == 1


def test_retry_authorizes_with_dedicated_permission(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
    authorization_policy,
):
    service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Task generation failed",
        scheduler_capability=scheduler_capability,
    )

    authorization_policy.authorize_occurrence_action.reset_mock()

    result = service.retry_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    assert result.status == TaskScheduleOccurrenceStatus.PENDING
    assert result.failure_reason is None

    authorization_policy.authorize_occurrence_action.assert_called_once_with(
        actor=staff_actor_context,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id=occurrence.business_id,
        client_id=occurrence.client_id,
        target_occurrence_id=occurrence.occurrence_id,
    )


def test_retry_does_not_modify_when_authorization_fails(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
    authorization_policy,
    repository,
):
    service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Task generation failed",
        scheduler_capability=scheduler_capability,
    )

    failed_occurrence = repository.get_by_id(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
    )

    authorization_policy.authorize_occurrence_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.retry_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            actor_context=staff_actor_context,
        )

    unchanged = repository.get_by_id(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
    )

    assert unchanged == failed_occurrence
    assert unchanged.status == TaskScheduleOccurrenceStatus.FAILED


def test_retry_rejects_pending_occurrence(
    service,
    occurrence,
    staff_actor_context,
):
    with pytest.raises(ValueError):
        service.retry_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            actor_context=staff_actor_context,
        )


def test_retry_rejects_generated_occurrence(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
):
    service.mark_as_generated(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        uuid4(),
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.retry_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            actor_context=staff_actor_context,
        )


def test_retry_rejects_skipped_occurrence(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
):
    service.mark_as_skipped(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Schedule disabled",
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.retry_occurrence(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            actor_context=staff_actor_context,
        )


def test_retry_rejects_unknown_occurrence(
    service,
    staff_actor_context,
):
    with pytest.raises(ValueError):
        service.retry_occurrence(
            uuid4(),
            "hotel",
            "gardenia",
            actor_context=staff_actor_context,
        )


# ---------------------------------------------------------
# MARK AS SKIPPED
# ---------------------------------------------------------

def test_mark_as_skipped(
    service,
    occurrence,
    scheduler_capability,
):
    result = service.mark_as_skipped(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Schedule was disabled",
        scheduler_capability=scheduler_capability,
    )

    assert result.status == TaskScheduleOccurrenceStatus.SKIPPED
    assert result.skip_reason == "Schedule was disabled"
    assert result.task_id is None
    assert result.generated_at is None
    assert result.failure_reason is None


def test_skip_reason_cannot_be_empty(
    service,
    occurrence,
    scheduler_capability,
):
    with pytest.raises(ValueError):
        service.mark_as_skipped(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "   ",
            scheduler_capability=scheduler_capability,
        )


def test_cannot_skip_generated_occurrence(
    service,
    occurrence,
    scheduler_capability,
):
    service.mark_as_generated(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        uuid4(),
        scheduler_capability=scheduler_capability,
    )

    with pytest.raises(ValueError):
        service.mark_as_skipped(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "Schedule disabled",
            scheduler_capability=scheduler_capability,
        )


def test_mark_as_skipped_requires_scheduler_capability(
    service,
    occurrence,
):
    with pytest.raises(PermissionError):
        service.mark_as_skipped(
            occurrence.occurrence_id,
            occurrence.business_id,
            occurrence.client_id,
            "Schedule disabled",
            scheduler_capability=SchedulerCapability(),
        )


# ---------------------------------------------------------
# COMPLETE RETRY LIFECYCLE
# ---------------------------------------------------------

def test_failed_occurrence_can_be_retried_and_generated(
    service,
    occurrence,
    scheduler_capability,
    staff_actor_context,
):
    failed = service.mark_as_failed(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        "Temporary database error",
        scheduler_capability=scheduler_capability,
    )

    retried = service.retry_occurrence(
        occurrence.occurrence_id,
        occurrence.business_id,
        occurrence.client_id,
        actor_context=staff_actor_context,
    )

    task_id = uuid4()

    generated = service.mark_as_generated(
        retried.occurrence_id,
        retried.business_id,
        retried.client_id,
        task_id,
        scheduler_capability=scheduler_capability,
    )

    assert generated.occurrence_id == failed.occurrence_id
    assert generated.status == TaskScheduleOccurrenceStatus.GENERATED
    assert generated.attempt_count == 2
    assert generated.task_id == task_id
    assert generated.failure_reason is None
