
import pytest
from unittest.mock import Mock
from types import SimpleNamespace
from uuid import uuid4

from agent.permissions import Permission
from agent.authorization_service import AuthorizationError
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.staff import StaffRole
from agent.operational_tasks import (
    OperationalTaskService,
    InMemoryOperationalTaskRepository,
    OperationalTaskStatus,
)


# ------------------------------------------
# TEST TENANT AND ACTOR IDENTIFIERS
# ------------------------------------------

BUSINESS_ID = "business_101"
CLIENT_ID = "client_101"
USER_ID = "user_101"
STAFF_ID = "staff_101"


# ------------------------------------------
# FAKE DEPARTMENT SERVICE
# ------------------------------------------

class FakeDepartmentService:

    def __init__(self):
        self.departments = {}

    def add_department(
        self,
        department_id,
        business_id,
        client_id,
        is_active=True,
    ):
        self.departments[department_id] = {
            "business_id": business_id,
            "client_id": client_id,
            "is_active": is_active,
        }

    def validate_active_department(
        self,
        department_id,
        business_id,
        client_id,
    ):
        department = self.departments.get(department_id)

        if (
            department is None
            or department["business_id"] != business_id
            or department["client_id"] != client_id
        ):
            raise ValueError("Department not found")

        if not department["is_active"]:
            raise ValueError(
                "Inactive departments cannot receive new tasks"
            )

        return department


# ------------------------------------------
# FAKE LOCATION SERVICE
# ------------------------------------------

class FakeLocationService:

    def __init__(self):
        self.locations = {}

    def add_location(
        self,
        location_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        is_active=True,
    ):
        self.locations[location_id] = {
            "business_id": business_id,
            "client_id": client_id,
            "is_active": is_active,
        }

    def get_location(
        self,
        location_id,
        business_id,
        client_id,
    ):
        location = self.locations.get(location_id)

        if (
            location is None
            or location["business_id"] != business_id
            or location["client_id"] != client_id
        ):
            raise ValueError(
                "Location does not exist within this tenant"
            )

        return SimpleNamespace(**location)


# ------------------------------------------
# FAKE ROOM SERVICE
# ------------------------------------------

class FakeRoomService:

    def __init__(self):
        self.rooms = {}

    def add_room(
        self,
        room_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    ):
        self.rooms[room_id] = {
            "business_id": business_id,
            "client_id": client_id,
        }

    def get_room_by_id(
        self,
        room_id,
        business_id,
        client_id,
    ):
        room = self.rooms.get(room_id)

        if (
            room is None
            or room["business_id"] != business_id
            or room["client_id"] != client_id
        ):
            return None

        return SimpleNamespace(**room)


# ------------------------------------------
# FIXTURES
# ------------------------------------------

@pytest.fixture
def department_id():
    return uuid4()


@pytest.fixture
def department_service(department_id):
    service = FakeDepartmentService()

    # Register an active department for the test tenant.
    service.add_department(
        department_id=department_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    return service


@pytest.fixture
def location_service():
    return FakeLocationService()


@pytest.fixture
def room_service():
    return FakeRoomService()


@pytest.fixture
def repository():
    return InMemoryOperationalTaskRepository()


@pytest.fixture
def activity_log_service():
    # Mock allows us to inspect whether a lifecycle event was logged.
    return Mock()


@pytest.fixture
def authorization_policy():
    # Authorization succeeds by default unless a test configures denial.
    return Mock()


@pytest.fixture
def service(
    repository,
    department_service,
    location_service,
    room_service,
    activity_log_service,
    authorization_policy,
):
    return OperationalTaskService(
        repository=repository,
        department_service=department_service,
        location_service=location_service,
        room_service=room_service,
        request_service=Mock(),
        occurrence_service=Mock(),
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy,
    )


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id=STAFF_ID,
        user_id=USER_ID,
        staff_id=STAFF_ID,
        staff_role=StaffRole.HOUSEKEEPING_ATTENDANT,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


# ------------------------------------------
# TEST HELPER
# ------------------------------------------


def create_test_task(
    service,
    department_id,
    actor_context,
    requires_verification=True,
    **kwargs,
):
    return service.create_task(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=department_id,
        title="Clean guest room",
        actor_context=actor_context,
        requires_verification=requires_verification,
        **kwargs,
    )



# ------------------------------------------
# TEST 1:
# AUTHORIZED ASSIGNEE CAN START TASK
# ------------------------------------------

def test_authorized_assignee_can_start_task(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
    )

    assert task.status == OperationalTaskStatus.OPEN

    result = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    assert result.status == OperationalTaskStatus.IN_PROGRESS

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_START,
        task=task,
    )


# ------------------------------------------
# TEST 2:
# UNAUTHORIZED ACTOR CANNOT START TASK
# ------------------------------------------

def test_unauthorized_actor_cannot_start_task(
    service,
    authorization_policy,
    repository,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
    )

    # Ignore any activity logs generated during task creation.
    activity_log_service.reset_mock()

    authorization_policy.authorize_task_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.start_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    # The task must remain unchanged.
    stored_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert stored_task.status == OperationalTaskStatus.OPEN

    # A denied start must not generate a successful start activity log.
    activity_log_service.log_activity.assert_not_called()


# ------------------------------------------
# TEST 3:
# ALREADY STARTED TASK CANNOT BE STARTED AGAIN
# ------------------------------------------

def test_authorized_actor_cannot_start_already_started_task(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
    )

    # First start: succeeds.
    first_result = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    assert first_result.status == OperationalTaskStatus.IN_PROGRESS

    # Second start: must fail because the task is no longer OPEN.
    with pytest.raises(
        ValueError,
        match="Only open tasks can be started",
    ):
        service.start_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    # Authorization is checked before lifecycle validation.
    assert (
        authorization_policy.authorize_task_action.call_count == 2
    )




def create_test_task(
    service,
    department_id,
    actor_context,
    requires_verification=True,
    **kwargs,
):
    return service.create_task(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=department_id,
        title="Clean guest room",
        actor_context=actor_context,
        requires_verification=requires_verification,
        **kwargs,
    )



def test_authorized_assignee_can_complete_task(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    # Create a task that does not require verification.
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=False,
    )

    # A task must be IN_PROGRESS before completion.
    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    assert started_task.status == OperationalTaskStatus.IN_PROGRESS

    # Complete the task.
    result = service.complete_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note="Room cleaned successfully",
    )

    assert result.status == OperationalTaskStatus.COMPLETED
    assert result.completed_by_id == actor_context.actor_id
    assert result.completion_note == "Room cleaned successfully"
    assert result.completed_at is not None

    authorization_policy.authorize_task_action.assert_any_call(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_COMPLETE,
        task=started_task,
    )




def test_unauthorized_actor_cannot_complete_task(
    service,
    authorization_policy,
    repository,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=False,
    )

    # Move task to IN_PROGRESS.
    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    # Ignore logs generated during creation and starting.
    activity_log_service.reset_mock()

    # Deny completion.
    authorization_policy.authorize_task_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    stored_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    # The task must remain IN_PROGRESS.
    assert stored_task.status == OperationalTaskStatus.IN_PROGRESS

    # No successful completion event should be recorded.
    activity_log_service.log_activity.assert_not_called()




def test_task_requiring_verification_cannot_be_completed_directly(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    with pytest.raises(
        ValueError,
        match="This task requires verification",
    ):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    # Authorization should still have been checked.
    # Authorization should still have been checked.
    call = authorization_policy.authorize_task_action.call_args

    assert call.kwargs["actor"] == actor_context
    assert call.kwargs["permission"] == Permission.OPERATIONAL_TASK_COMPLETE
    assert call.kwargs["task"].task_id == task.task_id
    assert call.kwargs["task"].status == OperationalTaskStatus.IN_PROGRESS



def test_authorized_assignee_can_submit_for_verification(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    # First transition: OPEN -> IN_PROGRESS
    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    assert started_task.status == OperationalTaskStatus.IN_PROGRESS

    # Reset to isolate the submission authorization call.
    authorization_policy.reset_mock()

    # Second transition: IN_PROGRESS -> AWAITING_VERIFICATION
    result = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note="Room cleaned successfully",
    )

    assert result.status == OperationalTaskStatus.AWAITING_VERIFICATION
    assert result.completed_by_id == actor_context.actor_id
    assert result.completion_note == "Room cleaned successfully"
    assert result.completed_at is not None

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
        task=started_task,
    )




def test_unauthorized_actor_cannot_submit_for_verification(
    service,
    authorization_policy,
    repository,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    # Ignore logs generated during creation and starting.
    activity_log_service.reset_mock()

    authorization_policy.authorize_task_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    stored_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    # Authorization failure must not change task status.
    assert stored_task.status == OperationalTaskStatus.IN_PROGRESS

    activity_log_service.log_activity.assert_not_called()





def test_task_cannot_be_submitted_before_starting(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    assert task.status == OperationalTaskStatus.OPEN

    with pytest.raises(
        ValueError,
        match="Only in-progress tasks can be submitted for verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    # Authorization is checked before lifecycle validation.
    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
        task=task,
    )





def test_task_without_verification_requirement_cannot_be_submitted(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=False,
    )

    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    authorization_policy.reset_mock()

    with pytest.raises(
        ValueError,
        match="This task does not require verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
        task=started_task,
    )




def test_authorized_supervisor_can_verify_task(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    # OPEN -> IN_PROGRESS
    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    # IN_PROGRESS -> AWAITING_VERIFICATION
    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note="Room cleaned successfully",
    )

    assert (
        submitted_task.status
        == OperationalTaskStatus.AWAITING_VERIFICATION
    )

    # Isolate the verification authorization call.
    authorization_policy.reset_mock()

    # AWAITING_VERIFICATION -> COMPLETED
    result = service.verify_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        verification_note="Cleaning quality approved",
    )

    assert result.status == OperationalTaskStatus.COMPLETED
    assert result.verified_by_id == actor_context.actor_id
    assert result.verification_note == "Cleaning quality approved"
    assert result.verified_at is not None

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_VERIFY,
        task=submitted_task,
    )




def test_unauthorized_actor_cannot_verify_task(
    service,
    authorization_policy,
    repository,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    # Ignore activity logs from previous transitions.
    activity_log_service.reset_mock()

    authorization_policy.authorize_task_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    stored_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    # The task must remain awaiting verification.
    assert (
        stored_task.status
        == OperationalTaskStatus.AWAITING_VERIFICATION
    )

    # No successful verification activity should be logged.
    activity_log_service.log_activity.assert_not_called()




def test_task_not_awaiting_verification_cannot_be_verified(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    # Task is only IN_PROGRESS, not AWAITING_VERIFICATION.
    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    authorization_policy.reset_mock()

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be verified",
    ):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
        )

    # Authorization must happen before lifecycle validation.
    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_VERIFY,
        task=started_task,
    )




def test_authorized_supervisor_can_reject_verification(
    service,
    authorization_policy,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    # OPEN -> IN_PROGRESS
    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    # IN_PROGRESS -> AWAITING_VERIFICATION
    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        completion_note="Room cleaned",
    )

    assert (
        submitted_task.status
        == OperationalTaskStatus.AWAITING_VERIFICATION
    )

    authorization_policy.reset_mock()
    activity_log_service.reset_mock()

    # AWAITING_VERIFICATION -> IN_PROGRESS
    result = service.reject_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
        reason="Bathroom cleaning needs improvement",
    )

    assert result.status == OperationalTaskStatus.IN_PROGRESS

    # Previous completion details must be cleared.
    assert result.completed_at is None
    assert result.completed_by_id is None
    assert result.completion_note is None

    # Previous verification details must also be cleared.
    assert result.verified_at is None
    assert result.verified_by_id is None
    assert result.verification_note is None

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_REJECT,
        task=submitted_task,
    )

    activity_log_service.log_activity.assert_called_once()

    log_kwargs = activity_log_service.log_activity.call_args.kwargs

    assert log_kwargs["action"] == "verification_rejected"
    assert log_kwargs["reason"] == "Bathroom cleaning needs improvement"




def test_unauthorized_actor_cannot_reject_verification(
    service,
    authorization_policy,
    repository,
    department_id,
    actor_context,
    activity_log_service,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    activity_log_service.reset_mock()

    authorization_policy.authorize_task_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
            reason="Cleaning needs improvement",
        )

    stored_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    # Unauthorized rejection must not change the task.
    assert (
        stored_task.status
        == OperationalTaskStatus.AWAITING_VERIFICATION
    )

    activity_log_service.log_activity.assert_not_called()




def test_task_not_awaiting_verification_cannot_be_rejected(
    service,
    authorization_policy,
    department_id,
    actor_context,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    authorization_policy.reset_mock()

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be rejected",
    ):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
            reason="Cleaning needs improvement",
        )

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_REJECT,
        task=started_task,
    )




@pytest.mark.parametrize(
    "reason",
    [
        "",
        "   ",
        "\n\t",
    ],
)
def test_rejection_requires_non_empty_reason(
    service,
    authorization_policy,
    department_id,
    actor_context,
    reason,
):
    task = create_test_task(
        service,
        department_id,
        actor_context,
        requires_verification=True,
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    authorization_policy.reset_mock()

    with pytest.raises(
        ValueError,
        match="Rejection reason is required",
    ):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
            reason=reason,
        )

    authorization_policy.authorize_task_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.OPERATIONAL_TASK_REJECT,
        task=submitted_task,
    )
