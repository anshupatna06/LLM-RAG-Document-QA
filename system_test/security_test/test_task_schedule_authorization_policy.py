
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.task_schedule_authorization_policy import (
    TaskScheduleAuthorizationPolicy,
)


@pytest.fixture
def authorization_service():
    return MagicMock()


@pytest.fixture
def staff_service():
    return MagicMock()


@pytest.fixture
def tenant_membership_service():
    return MagicMock()


@pytest.fixture
def task_schedule_repository():
    return MagicMock()


@pytest.fixture
def policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    task_schedule_repository,
):
    return TaskScheduleAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        task_schedule_repository=task_schedule_repository,
    )


@pytest.fixture
def staff_actor():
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
def tenant_member_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership-101",
        tenant_membership_id="membership-101",
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
    )


@pytest.fixture
def active_staff():
    return SimpleNamespace(
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.FRONT_OFFICE_MANAGER,
        is_active=True,
    )


@pytest.fixture
def active_membership():
    return SimpleNamespace(
        membership_id="membership-101",
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
        role=TenantMembershipRole.TENANT_ADMIN,
        is_active=True,
    )


@pytest.fixture
def schedule_id():
    return uuid4()


@pytest.fixture
def active_schedule(schedule_id):
    return SimpleNamespace(
        schedule_id=schedule_id,
        business_id="hotel",
        client_id="gardenia",
        is_active=True,
    )


# ---------------------------------------------------------
# ACTOR IDENTITY VALIDATION
# ---------------------------------------------------------


def test_valid_active_staff_identity(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.validate_actor_identity(
        actor=staff_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    staff_service.get_staff.assert_called_once_with(
        staff_id="staff-101",
        business_id="hotel",
        client_id="gardenia",
    )


def test_missing_staff_rejected(
    policy,
    staff_service,
    staff_actor,
):
    staff_service.get_staff.return_value = None

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_inactive_staff_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.is_active = False
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_staff_user_id_mismatch_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.user_id = "different-user"
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_staff_role_mismatch_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.role = StaffRole.RECEPTIONIST
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_valid_active_tenant_membership_identity(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    result = policy.validate_actor_identity(
        actor=tenant_member_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    tenant_membership_service.get_active_membership.assert_called_once_with(
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
    )


def test_missing_tenant_membership_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
):
    tenant_membership_service.get_active_membership.return_value = None

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_inactive_tenant_membership_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.is_active = False
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_membership_role_mismatch_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.role = TenantMembershipRole.MANAGER
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_actor_tenant_mismatch_rejected(
    policy,
    staff_service,
    staff_actor,
):
    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="another-hotel",
            client_id="gardenia",
        )

    staff_service.get_staff.assert_not_called()


# ---------------------------------------------------------
# INDIVIDUAL SCHEDULE AUTHORIZATION
# ---------------------------------------------------------


def test_authorize_schedule_view_for_valid_staff(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
    task_schedule_repository,
    active_schedule,
    schedule_id,
):
    staff_service.get_staff.return_value = active_staff
    task_schedule_repository.get_by_id.return_value = active_schedule

    result = policy.authorize_schedule_action(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_schedule_id=schedule_id,
    )

    assert result is None

    task_schedule_repository.get_by_id.assert_called_once_with(
        schedule_id=schedule_id,
        business_id="hotel",
        client_id="gardenia",
    )

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
    )


def test_authorize_schedule_update_for_valid_tenant_member(
    policy,
    authorization_service,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
    task_schedule_repository,
    active_schedule,
    schedule_id,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )
    task_schedule_repository.get_by_id.return_value = active_schedule

    result = policy.authorize_schedule_action(
        actor=tenant_member_actor,
        permission=Permission.TASK_SCHEDULE_UPDATE,
        business_id="hotel",
        client_id="gardenia",
        target_schedule_id=schedule_id,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_member_actor,
        permission=Permission.TASK_SCHEDULE_UPDATE,
        business_id="hotel",
        client_id="gardenia",
    )


def test_missing_target_schedule_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    task_schedule_repository,
    authorization_service,
    schedule_id,
):
    staff_service.get_staff.return_value = active_staff
    task_schedule_repository.get_by_id.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_schedule_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_schedule_id=schedule_id,
        )

    authorization_service.authorize.assert_not_called()


@pytest.mark.parametrize(
    "permission",
    [
        Permission.TASK_SCHEDULE_VIEW,
        Permission.TASK_SCHEDULE_UPDATE,
        Permission.TASK_SCHEDULE_RESCHEDULE,
        Permission.TASK_SCHEDULE_CANCEL,
        Permission.TASK_SCHEDULE_ACTIVATE,
        Permission.TASK_SCHEDULE_DEACTIVATE,
    ],
)
def test_target_schedule_required_for_target_permissions(
    policy,
    staff_actor,
    staff_service,
    active_staff,
    authorization_service,
    permission,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_schedule_action(
            actor=staff_actor,
            permission=permission,
            business_id="hotel",
            client_id="gardenia",
            target_schedule_id=None,
        )

    authorization_service.authorize.assert_not_called()


def test_invalid_schedule_id_rejected(
    policy,
    staff_actor,
    staff_service,
    active_staff,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_schedule_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_schedule_id="not-a-uuid",
        )

    authorization_service.authorize.assert_not_called()


@pytest.mark.parametrize(
    "permission",
    [
        Permission.ROOM_VIEW,
        Permission.ROOM_UPDATE,
    ],
)
def test_unrelated_permission_rejected(
    policy,
    staff_actor,
    staff_service,
    active_staff,
    authorization_service,
    permission,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_schedule_action(
            actor=staff_actor,
            permission=permission,
            business_id="hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()


# ---------------------------------------------------------
# COLLECTION AUTHORIZATION
# ---------------------------------------------------------


def test_authorize_schedule_collection_for_valid_staff(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.authorize_schedule_collection(
        actor=staff_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
    )


def test_authorize_schedule_collection_for_valid_tenant_member(
    policy,
    authorization_service,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    result = policy.authorize_schedule_collection(
        actor=tenant_member_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_member_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
    )


def test_invalid_tenant_ids_rejected(
    policy,
    staff_actor,
    staff_service,
    authorization_service,
):
    with pytest.raises(AuthorizationError):
        policy.authorize_schedule_collection(
            actor=staff_actor,
            business_id=" ",
            client_id="gardenia",
        )

    staff_service.get_staff.assert_not_called()
    authorization_service.authorize.assert_not_called()
