from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from uuid import uuid4

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.operational_task_authorization import (
    OperationalTaskAuthorizationPolicy,
)
from agent.authorization_service import AuthorizationError


BUSINESS_ID = "business_101"
CLIENT_ID = "client_101"
USER_ID = "user_101"
STAFF_ID = "staff_101"


# ------------------------------------------
# FIXTURES
# ------------------------------------------

@pytest.fixture
def authorization_service():
    return Mock()


@pytest.fixture
def staff_service():
    return Mock()


@pytest.fixture
def work_assignment_service():
    return Mock()


@pytest.fixture
def policy(
    authorization_service,
    staff_service,
    work_assignment_service,
):
    return OperationalTaskAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        work_assignment_service=work_assignment_service,
    )


@pytest.fixture
def actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id=STAFF_ID,
        user_id=USER_ID,
        staff_id=STAFF_ID,
        staff_role=StaffRole.HOUSEKEEPING_ATTENDANT,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


@pytest.fixture
def task():
    return SimpleNamespace(
        task_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=uuid4(),
    )


def make_staff(
    staff_id=STAFF_ID,
    user_id=USER_ID,
    department_id=None,
    role=StaffRole.HOUSEKEEPING_ATTENDANT,
    is_active=True,
    business_id=BUSINESS_ID,
    client_id=CLIENT_ID,
):
    return SimpleNamespace(
        staff_id=staff_id,
        user_id=user_id,
        department_id=department_id,
        role=role,
        is_active=is_active,
        business_id=business_id,
        client_id=client_id,
    )


def make_assignment(
    staff_id=STAFF_ID,
    task_id=None,
    is_lead=False,
    removed_at=None,
):
    return SimpleNamespace(
        assignment_id=uuid4(),
        staff_id=staff_id,
        task_id=task_id,
        is_lead=is_lead,
        removed_at=removed_at,
    )


# ------------------------------------------
# WORKER AUTHORIZATION
# ------------------------------------------

@pytest.mark.parametrize(
    "permission",
    [   
        Permission.OPERATIONAL_TASK_START,
        Permission.OPERATIONAL_TASK_UPDATE,
        Permission.OPERATIONAL_TASK_COMPLETE,
        Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
    ],
)
@pytest.mark.parametrize("is_lead", [True, False])
def test_active_assignee_can_perform_worker_operations(
    policy,
    actor,
    task,
    staff_service,
    work_assignment_service,
    authorization_service,
    permission,
    is_lead,
):
    """
    Both lead and regular active assignees can perform
    permitted worker-level task operations.
    """

    staff_service.get_staff.return_value = make_staff(
        department_id=task.department_id,
    )

    work_assignment_service.get_task_assignments.return_value = [
        make_assignment(
            staff_id=STAFF_ID,
            task_id=task.task_id,
            is_lead=is_lead,
        )
    ]

    result = policy.authorize_task_action(
        actor=actor,
        permission=permission,
        task=task,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=actor,
        permission=permission,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def test_removed_assignee_cannot_perform_worker_operation(
    policy,
    actor,
    task,
    staff_service,
    work_assignment_service,
):
    staff_service.get_staff.return_value = make_staff(
        department_id=task.department_id,
    )

    work_assignment_service.get_task_assignments.return_value = [
        make_assignment(
            task_id=task.task_id,
            removed_at=object(),
        )
    ]

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=actor,
            permission=Permission.OPERATIONAL_TASK_UPDATE,
            task=task,
        )


def test_unassigned_staff_cannot_perform_worker_operation(
    policy,
    actor,
    task,
    staff_service,
    work_assignment_service,
):
    staff_service.get_staff.return_value = make_staff(
        department_id=task.department_id,
    )

    work_assignment_service.get_task_assignments.return_value = []

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=actor,
            permission=Permission.OPERATIONAL_TASK_COMPLETE,
            task=task,
        )


# ------------------------------------------
# VERIFICATION AUTHORIZATION
# ------------------------------------------

@pytest.mark.parametrize(
    "permission",
    [
        Permission.OPERATIONAL_TASK_VERIFY,
        Permission.OPERATIONAL_TASK_REJECT,
    ],
)
def test_active_department_supervisor_can_verify_without_assignment(
    policy,
    task,
    staff_service,
    work_assignment_service,
    authorization_service,
    permission,
):
    """
    An active supervisor of the task's department can verify
    or reject without being assigned to that task.
    """

    supervisor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="supervisor_101",
        user_id="supervisor_user_101",
        staff_id="supervisor_101",
        staff_role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    staff_service.get_staff.return_value = make_staff(
        staff_id="supervisor_101",
        user_id="supervisor_user_101",
        department_id=task.department_id,
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
    )

    result = policy.authorize_task_action(
        actor=supervisor,
        permission=permission,
        task=task,
    )

    assert result is None

    # Verification authority comes from department membership,
    # not from an active task assignment.
    work_assignment_service.get_task_assignments.assert_not_called()

    authorization_service.authorize.assert_called_once_with(
        actor=supervisor,
        permission=permission,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def test_supervisor_from_another_department_cannot_verify(
    policy,
    task,
    staff_service,
):
    supervisor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="supervisor_101",
        user_id="supervisor_user_101",
        staff_id="supervisor_101",
        staff_role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    staff_service.get_staff.return_value = make_staff(
        staff_id="supervisor_101",
        user_id="supervisor_user_101",
        department_id=uuid4(),
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=supervisor,
            permission=Permission.OPERATIONAL_TASK_VERIFY,
            task=task,
        )


def test_inactive_supervisor_cannot_verify(
    policy,
    task,
    staff_service,
):
    supervisor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="supervisor_101",
        user_id="supervisor_user_101",
        staff_id="supervisor_101",
        staff_role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    staff_service.get_staff.return_value = make_staff(
        staff_id="supervisor_101",
        user_id="supervisor_user_101",
        department_id=task.department_id,
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        is_active=False,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=supervisor,
            permission=Permission.OPERATIONAL_TASK_VERIFY,
            task=task,
        )


# ------------------------------------------
# ACTOR IDENTITY VALIDATION
# ------------------------------------------

def test_actor_cannot_use_another_staff_identity(
    policy,
    actor,
    task,
    staff_service,
):
    """
    The Staff record must belong to the authenticated User
    represented by ActorContext.
    """

    staff_service.get_staff.return_value = make_staff(
        staff_id=STAFF_ID,
        user_id="another_user_999",
        department_id=task.department_id,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=actor,
            permission=Permission.OPERATIONAL_TASK_UPDATE,
            task=task,
        )


def test_staff_from_another_tenant_cannot_access_task(
    policy,
    actor,
    task,
    staff_service,
):
    staff_service.get_staff.return_value = make_staff(
        department_id=task.department_id,
        business_id="another_business",
        client_id=CLIENT_ID,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=actor,
            permission=Permission.OPERATIONAL_TASK_UPDATE,
            task=task,
        )







def test_unassigned_staff_cannot_start_task(
    policy,
    actor,
    task,
    work_assignment_service,
):
    work_assignment_service.get_task_assignments.return_value = []

    with pytest.raises(AuthorizationError):
        policy.authorize_task_action(
            actor=actor,
            permission=Permission.OPERATIONAL_TASK_START,
            task=task,
        )
