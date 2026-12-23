
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import (
    AuthorizationError,
    AuthorizationService,
)
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.task_schedule_occurrence_authorization_policy import (
    TaskScheduleOccurrenceAuthorizationPolicy,
)


# ---------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------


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
def task_schedule_occurrence_repository():
    return MagicMock()


@pytest.fixture
def policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    task_schedule_occurrence_repository,
):
    return TaskScheduleOccurrenceAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        task_schedule_occurrence_repository=(
            task_schedule_occurrence_repository
        ),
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
def occurrence_id():
    return uuid4()


@pytest.fixture
def active_occurrence(occurrence_id):
    return SimpleNamespace(
        occurrence_id=occurrence_id,
        schedule_id=uuid4(),
        business_id="hotel",
        client_id="gardenia",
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


def test_membership_id_mismatch_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.membership_id = "different-membership"
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )


# ---------------------------------------------------------
# TENANT VALIDATION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "business_id,client_id",
    [
        ("", "gardenia"),
        ("hotel", ""),
        ("   ", "gardenia"),
        ("hotel", "   "),
        (None, "gardenia"),
        ("hotel", None),
        (123, "gardenia"),
        ("hotel", 123),
    ],
)
def test_invalid_tenant_ids_rejected(
    policy,
    staff_actor,
    business_id,
    client_id,
):
    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id=business_id,
            client_id=client_id,
        )


def test_actor_from_different_tenant_rejected(
    policy,
    staff_actor,
):
    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="another-hotel",
            client_id="gardenia",
        )


def test_invalid_actor_type_rejected(
    policy,
):
    invalid_actor = ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system-101",
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=invalid_actor,
            business_id="hotel",
            client_id="gardenia",
        )


# ---------------------------------------------------------
# INDIVIDUAL OCCURRENCE ACTION AUTHORIZATION
# ---------------------------------------------------------


def test_front_office_manager_can_view_occurrence(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    result = policy.authorize_occurrence_action(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None

    task_schedule_occurrence_repository.get_by_id.assert_called_once_with(
        occurrence_id=occurrence_id,
        business_id="hotel",
        client_id="gardenia",
    )

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_VIEW,
        business_id="hotel",
        client_id="gardenia",
    )


def test_front_office_manager_can_retry_occurrence(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    result = policy.authorize_occurrence_action(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
    )


def test_tenant_admin_can_retry_occurrence(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
    authorization_service,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    result = policy.authorize_occurrence_action(
        actor=tenant_member_actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_member_actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
    )


def test_missing_occurrence_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    task_schedule_occurrence_repository,
    occurrence_id,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff
    task_schedule_occurrence_repository.get_by_id.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_occurrence_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_occurrence_id=occurrence_id,
        )

    authorization_service.authorize.assert_not_called()


def test_missing_target_occurrence_id_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_occurrence_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id="hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()


def test_invalid_target_occurrence_id_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_occurrence_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_occurrence_id="not-a-uuid",
        )


def test_unsupported_permission_rejected(
    policy,
    staff_service,
    staff_actor,
):
    with pytest.raises(AuthorizationError):
        policy.authorize_occurrence_action(
            actor=staff_actor,
            permission=Permission.TASK_SCHEDULE_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )

    staff_service.get_staff.assert_not_called()


# ---------------------------------------------------------
# COLLECTION AUTHORIZATION
# ---------------------------------------------------------


def test_staff_can_view_occurrence_collection(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    authorization_service,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.authorize_occurrence_collection(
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


def test_tenant_admin_can_view_occurrence_collection(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
    authorization_service,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    result = policy.authorize_occurrence_collection(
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


# ---------------------------------------------------------
# REAL AUTHORIZATION SERVICE: ROLE PERMISSION ENFORCEMENT
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "role",
    [
        StaffRole.FRONT_OFFICE_MANAGER,
        StaffRole.HOUSEKEEPING_SUPERVISOR,
    ],
)
def test_authorized_staff_roles_can_retry_occurrence(
    role,
    staff_service,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
):
    authorization_service = AuthorizationService()

    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-101",
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=role,
    )

    staff = SimpleNamespace(
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        role=role,
        is_active=True,
    )

    staff_service.get_staff.return_value = staff
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    policy = TaskScheduleOccurrenceAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=MagicMock(),
        task_schedule_occurrence_repository=(
            task_schedule_occurrence_repository
        ),
    )

    result = policy.authorize_occurrence_action(
        actor=actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None


@pytest.mark.parametrize(
    "role",
    [
        StaffRole.RECEPTIONIST,
        StaffRole.HOUSEKEEPING_ATTENDANT,
        StaffRole.DEPARTMENT_STAFF,
    ],
)
def test_unauthorized_staff_roles_cannot_retry_occurrence(
    role,
    staff_service,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
):
    authorization_service = AuthorizationService()

    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-101",
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=role,
    )

    staff = SimpleNamespace(
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        role=role,
        is_active=True,
    )

    staff_service.get_staff.return_value = staff
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    policy = TaskScheduleOccurrenceAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=MagicMock(),
        task_schedule_occurrence_repository=(
            task_schedule_occurrence_repository
        ),
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_occurrence_action(
            actor=actor,
            permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
            business_id="hotel",
            client_id="gardenia",
            target_occurrence_id=occurrence_id,
        )


def test_tenant_admin_can_retry_occurrence_with_real_authorization(
    tenant_membership_service,
    active_membership,
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
):
    authorization_service = AuthorizationService()

    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    policy = TaskScheduleOccurrenceAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=MagicMock(),
        tenant_membership_service=tenant_membership_service,
        task_schedule_occurrence_repository=(
            task_schedule_occurrence_repository
        ),
    )

    actor = ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership-101",
        tenant_membership_id="membership-101",
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
    )

    result = policy.authorize_occurrence_action(
        actor=actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None


def test_manager_can_retry_occurrence_with_real_authorization(
    task_schedule_occurrence_repository,
    active_occurrence,
    occurrence_id,
):
    authorization_service = AuthorizationService()
    tenant_membership_service = MagicMock()

    manager_actor = ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership-manager",
        tenant_membership_id="membership-manager",
        user_id="user-manager",
        business_id="hotel",
        client_id="gardenia",
        tenant_membership_role=TenantMembershipRole.MANAGER,
    )

    manager_membership = SimpleNamespace(
        membership_id="membership-manager",
        user_id="user-manager",
        business_id="hotel",
        client_id="gardenia",
        role=TenantMembershipRole.MANAGER,
        is_active=True,
    )

    tenant_membership_service.get_active_membership.return_value = (
        manager_membership
    )
    task_schedule_occurrence_repository.get_by_id.return_value = (
        active_occurrence
    )

    policy = TaskScheduleOccurrenceAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=MagicMock(),
        tenant_membership_service=tenant_membership_service,
        task_schedule_occurrence_repository=(
            task_schedule_occurrence_repository
        ),
    )

    result = policy.authorize_occurrence_action(
        actor=manager_actor,
        permission=Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
        business_id="hotel",
        client_id="gardenia",
        target_occurrence_id=occurrence_id,
    )

    assert result is None
