
import pytest
from unittest.mock import MagicMock
from uuid import uuid4

from agent.staff_authorization_policy import (
    StaffAuthorizationPolicy,
)
from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.permissions import Permission
from agent.staff import StaffRecord, StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.authorization_service import AuthorizationError


# ==========================================================
# Fixtures
# ==========================================================

@pytest.fixture
def dependencies():
    authorization_service = MagicMock()
    staff_service = MagicMock()

    policy = StaffAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
    )

    return policy, authorization_service, staff_service


@pytest.fixture
def tenant_admin_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_admin",
        user_id="user_admin",
        tenant_membership_id="membership_admin",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def manager_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_manager",
        user_id="user_manager",
        tenant_membership_id="membership_manager",
        tenant_membership_role=TenantMembershipRole.MANAGER,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def staff_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_123",
        user_id="user_123",
        staff_id="staff_123",
        staff_role=StaffRole.RECEPTIONIST,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def target_staff():
    return StaffRecord(
        staff_id="staff_456",
        user_id="user_456",
        business_id="business_123",
        client_id="client_123",
        full_name="Target Staff",
        department_id=uuid4(),
        role=StaffRole.HOUSEKEEPING_ATTENDANT,
    )


@pytest.fixture
def own_staff():
    return StaffRecord(
        staff_id="staff_123",
        user_id="user_123",
        business_id="business_123",
        client_id="client_123",
        full_name="Current Staff",
        department_id=uuid4(),
        role=StaffRole.RECEPTIONIST,
    )


# ==========================================================
# Tenant Admin authorization
# ==========================================================

def test_tenant_admin_can_create_staff(
    dependencies,
    tenant_admin_actor,
):
    policy, authorization_service, _ = dependencies

    result = policy.authorize_staff_action(
        actor=tenant_admin_actor,
        permission=Permission.STAFF_CREATE,
        business_id="business_123",
        client_id="client_123",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_admin_actor,
        permission=Permission.STAFF_CREATE,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.mark.parametrize(
    "permission",
    [
        Permission.STAFF_VIEW,
        Permission.STAFF_UPDATE,
        Permission.STAFF_ACTIVATE,
        Permission.STAFF_DEACTIVATE,
        Permission.STAFF_CHANGE_ROLE,
        Permission.STAFF_ASSIGN_DEPARTMENT,
    ],
)
def test_tenant_admin_can_manage_staff(
    dependencies,
    tenant_admin_actor,
    target_staff,
    permission,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.return_value = target_staff

    result = policy.authorize_staff_action(
        actor=tenant_admin_actor,
        permission=permission,
        business_id="business_123",
        client_id="client_123",
        target_staff=target_staff,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_admin_actor,
        permission=permission,
        business_id="business_123",
        client_id="client_123",
    )


# ==========================================================
# Manager authorization
# ==========================================================

def test_manager_can_create_staff(
    dependencies,
    manager_actor,
):
    policy, authorization_service, _ = dependencies

    result = policy.authorize_staff_action(
        actor=manager_actor,
        permission=Permission.STAFF_CREATE,
        business_id="business_123",
        client_id="client_123",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=manager_actor,
        permission=Permission.STAFF_CREATE,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.mark.parametrize(
    "permission",
    [
        Permission.STAFF_VIEW,
        Permission.STAFF_UPDATE,
        Permission.STAFF_ACTIVATE,
        Permission.STAFF_DEACTIVATE,
        Permission.STAFF_CHANGE_ROLE,
        Permission.STAFF_ASSIGN_DEPARTMENT,
    ],
)
def test_manager_can_manage_staff(
    dependencies,
    manager_actor,
    target_staff,
    permission,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.return_value = target_staff

    result = policy.authorize_staff_action(
        actor=manager_actor,
        permission=permission,
        business_id="business_123",
        client_id="client_123",
        target_staff=target_staff,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=manager_actor,
        permission=permission,
        business_id="business_123",
        client_id="client_123",
    )


# ==========================================================
# Staff actor identity validation
# ==========================================================

def test_staff_can_view_own_record(
    dependencies,
    staff_actor,
    own_staff,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.return_value = own_staff

    result = policy.authorize_staff_action(
        actor=staff_actor,
        permission=Permission.STAFF_VIEW,
        business_id="business_123",
        client_id="client_123",
        target_staff=own_staff,
    )

    assert result is None

    assert staff_service.get_staff.call_count == 2

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.STAFF_VIEW,
        business_id="business_123",
        client_id="client_123",
    )


def test_staff_cannot_view_another_staff_record(
    dependencies,
    staff_actor,
    target_staff,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.side_effect = [
        StaffRecord(
            staff_id="staff_123",
            user_id="user_123",
            business_id="business_123",
            client_id="client_123",
            full_name="Current Staff",
            department_id=uuid4(),
            role=StaffRole.RECEPTIONIST,
        ),
        target_staff,
    ]

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=staff_actor,
            permission=Permission.STAFF_VIEW,
            business_id="business_123",
            client_id="client_123",
            target_staff=target_staff,
        )


@pytest.mark.parametrize(
    "permission",
    [
        Permission.STAFF_CREATE,
        Permission.STAFF_UPDATE,
        Permission.STAFF_ACTIVATE,
        Permission.STAFF_DEACTIVATE,
        Permission.STAFF_CHANGE_ROLE,
        Permission.STAFF_ASSIGN_DEPARTMENT,
    ],
)
def test_staff_cannot_perform_management_operations(
    dependencies,
    staff_actor,
    own_staff,
    permission,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.return_value = own_staff

    kwargs = {}

    if permission != Permission.STAFF_CREATE:
        kwargs["target_staff"] = own_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=staff_actor,
            permission=permission,
            business_id="business_123",
            client_id="client_123",
            **kwargs,
        )

    authorization_service.authorize.assert_not_called()


# ==========================================================
# Staff actor freshness validation
# ==========================================================

def test_inactive_staff_actor_is_rejected(
    dependencies,
    staff_actor,
    own_staff,
):
    policy, authorization_service, staff_service = dependencies

    inactive_staff = own_staff.model_copy(
        update={"is_active": False}
    )

    staff_service.get_staff.return_value = inactive_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=staff_actor,
            permission=Permission.STAFF_VIEW,
            business_id="business_123",
            client_id="client_123",
            target_staff=own_staff,
        )

    authorization_service.authorize.assert_not_called()


def test_stale_staff_role_is_rejected(
    dependencies,
    staff_actor,
    own_staff,
):
    policy, authorization_service, staff_service = dependencies

    changed_role_staff = own_staff.model_copy(
        update={"role": StaffRole.HOUSEKEEPING_SUPERVISOR}
    )

    staff_service.get_staff.return_value = changed_role_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=staff_actor,
            permission=Permission.STAFF_VIEW,
            business_id="business_123",
            client_id="client_123",
            target_staff=own_staff,
        )

    authorization_service.authorize.assert_not_called()


def test_staff_actor_with_mismatched_user_id_is_rejected(
    dependencies,
    staff_actor,
    own_staff,
):
    policy, authorization_service, staff_service = dependencies

    changed_user_staff = own_staff.model_copy(
        update={"user_id": "different_user"}
    )

    staff_service.get_staff.return_value = changed_user_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=staff_actor,
            permission=Permission.STAFF_VIEW,
            business_id="business_123",
            client_id="client_123",
            target_staff=own_staff,
        )

    authorization_service.authorize.assert_not_called()


# ==========================================================
# Target resource validation
# ==========================================================

def test_missing_target_is_rejected_for_update(
    dependencies,
    manager_actor,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_UPDATE,
            business_id="business_123",
            client_id="client_123",
        )

    authorization_service.authorize.assert_not_called()


def test_target_is_rejected_for_staff_creation(
    dependencies,
    manager_actor,
    target_staff,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_CREATE,
            business_id="business_123",
            client_id="client_123",
            target_staff=target_staff,
        )

    authorization_service.authorize.assert_not_called()


def test_nonexistent_target_staff_is_rejected(
    dependencies,
    manager_actor,
    target_staff,
):
    policy, authorization_service, staff_service = dependencies

    staff_service.get_staff.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_UPDATE,
            business_id="business_123",
            client_id="client_123",
            target_staff=target_staff,
        )

    authorization_service.authorize.assert_called_once()


def test_cross_tenant_target_staff_is_rejected(
    dependencies,
    manager_actor,
    target_staff,
):
    policy, authorization_service, staff_service = dependencies

    foreign_staff = target_staff.model_copy(
        update={"business_id": "another_business"}
    )

    staff_service.get_staff.return_value = foreign_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_UPDATE,
            business_id="business_123",
            client_id="client_123",
            target_staff=target_staff,
        )


# ==========================================================
# Actor and tenant validation
# ==========================================================

@pytest.mark.parametrize(
    "actor_type",
    [
        ActivityActorType.GUEST,
        ActivityActorType.SYSTEM,
        ActivityActorType.PLATFORM_ADMIN,
    ],
)
def test_unsupported_actor_types_are_rejected(
    dependencies,
    actor_type,
):
    policy, authorization_service, _ = dependencies

    if actor_type == ActivityActorType.GUEST:
        actor = ActorContext(
            actor_type=ActivityActorType.GUEST,
            actor_id="guest_123",
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
        )

    elif actor_type == ActivityActorType.SYSTEM:
        actor = ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system_123",
        )

    else:
        actor = ActorContext(
            actor_type=ActivityActorType.PLATFORM_ADMIN,
            actor_id="platform_123",
            platform_admin_id="platform_123",
        )

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=actor,
            permission=Permission.STAFF_CREATE,
            business_id="business_123",
            client_id="client_123",
        )

    authorization_service.authorize.assert_not_called()


def test_actor_from_another_business_is_rejected(
    dependencies,
    manager_actor,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_CREATE,
            business_id="another_business",
            client_id="client_123",
        )

    authorization_service.authorize.assert_not_called()


def test_actor_from_another_client_is_rejected(
    dependencies,
    manager_actor,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_CREATE,
            business_id="business_123",
            client_id="another_client",
        )

    authorization_service.authorize.assert_not_called()


def test_invalid_permission_is_rejected(
    dependencies,
    manager_actor,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.ROOM_VIEW,
            business_id="business_123",
            client_id="client_123",
        )

    authorization_service.authorize.assert_not_called()


@pytest.mark.parametrize(
    ("business_id", "client_id"),
    [
        ("", "client_123"),
        ("business_123", ""),
        (None, "client_123"),
        ("business_123", None),
    ],
)
def test_invalid_tenant_identifiers_are_rejected(
    dependencies,
    manager_actor,
    business_id,
    client_id,
):
    policy, authorization_service, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_staff_action(
            actor=manager_actor,
            permission=Permission.STAFF_CREATE,
            business_id=business_id,
            client_id=client_id,
        )

    authorization_service.authorize.assert_not_called()
