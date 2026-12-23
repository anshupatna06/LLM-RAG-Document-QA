from types import SimpleNamespace
from uuid import uuid4

import pytest
from unittest.mock import Mock
from agent.authorization_service import AuthorizationError

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationService
from agent.department_authorization_policy import (
    DepartmentAuthorizationPolicy,
)
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole

# Import AuthorizationError from the same module
# used by your StaffAuthorizationPolicy tests.


@pytest.fixture
def tenant():
    return {
        "business_id": "hotel",
        "client_id": "gardenia",
    }


@pytest.fixture
def authorization_service():
    return Mock(spec=AuthorizationService)


@pytest.fixture
def staff_service():
    return Mock()


@pytest.fixture
def department_repository():
    return Mock()


@pytest.fixture
def department_authorization_policy(
    authorization_service,
    staff_service,
    department_repository,
):
    return DepartmentAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        department_repository=department_repository,
    )


@pytest.fixture
def housekeeping_department(tenant):
    return SimpleNamespace(
        department_id=uuid4(),
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        name="Housekeeping",
        is_active=True,
    )


@pytest.fixture
def reception_department(tenant):
    return SimpleNamespace(
        department_id=uuid4(),
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        name="Reception",
        is_active=True,
    )


@pytest.fixture
def tenant_admin_actor(tenant):
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_101",
        user_id="user_101",
        tenant_membership_id="membership_101",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )


@pytest.fixture
def housekeeping_supervisor_actor(tenant):
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_101",
        staff_id="staff_101",
        user_id="user_101",
        staff_role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )


def test_tenant_admin_can_view_department(
    department_authorization_policy,
    tenant_admin_actor,
    housekeeping_department,
    department_repository,
    tenant,
):
    department_repository.get_by_id.return_value = (
        housekeeping_department
    )

    result = department_authorization_policy.authorize_department_action(
        actor=tenant_admin_actor,
        permission=Permission.DEPARTMENT_VIEW,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        target_department=housekeeping_department,
    )

    assert result is None

    department_repository.get_by_id.assert_called_once_with(
        housekeeping_department.department_id,
        tenant["business_id"],
        tenant["client_id"],
    )

    department_authorization_policy.authorization_service.authorize.assert_called_once()



def test_tenant_admin_can_create_department(
    department_authorization_policy,
    tenant_admin_actor,
    tenant,
):
    result = department_authorization_policy.authorize_department_action(
        actor=tenant_admin_actor,
        permission=Permission.DEPARTMENT_CREATE,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )

    assert result is None

    department_authorization_policy.authorization_service.authorize.assert_called_once_with(
        actor=tenant_admin_actor,
        permission=Permission.DEPARTMENT_CREATE,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )



def test_housekeeping_supervisor_can_view_own_department(
    department_authorization_policy,
    housekeeping_supervisor_actor,
    housekeeping_department,
    staff_service,
    department_repository,
    tenant,
):
    current_staff = SimpleNamespace(
        staff_id="staff_101",
        user_id="user_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        department_id=housekeeping_department.department_id,
        is_active=True,
    )

    staff_service.get_staff.return_value = current_staff

    department_repository.get_by_id.return_value = (
        housekeeping_department
    )

    result = department_authorization_policy.authorize_department_action(
        actor=housekeeping_supervisor_actor,
        permission=Permission.DEPARTMENT_VIEW,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        target_department=housekeeping_department,
    )

    assert result is None

    staff_service.get_staff.assert_called_once_with(
        staff_id="staff_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )



def test_housekeeping_supervisor_cannot_view_other_department(
    department_authorization_policy,
    housekeeping_supervisor_actor,
    reception_department,
    housekeeping_department,
    staff_service,
    department_repository,
    tenant,
):
    current_staff = SimpleNamespace(
        staff_id="staff_101",
        user_id="user_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        department_id=housekeeping_department.department_id,
        is_active=True,
    )

    staff_service.get_staff.return_value = current_staff

    department_repository.get_by_id.return_value = (
        reception_department
    )

    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_action(
            actor=housekeeping_supervisor_actor,
            permission=Permission.DEPARTMENT_VIEW,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            target_department=reception_department,
        )

    department_authorization_policy.authorization_service.authorize.assert_not_called()



def test_tenant_admin_can_access_department_collection(
    department_authorization_policy,
    tenant_admin_actor,
    tenant,
):
    result = department_authorization_policy.authorize_department_collection(
        actor=tenant_admin_actor,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )

    assert result is None

    department_authorization_policy.authorization_service.authorize.assert_called_once_with(
        actor=tenant_admin_actor,
        permission=Permission.DEPARTMENT_VIEW,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )



def test_housekeeping_supervisor_receives_own_department_scope(
    department_authorization_policy,
    housekeeping_supervisor_actor,
    housekeeping_department,
    staff_service,
    tenant,
):
    current_staff = SimpleNamespace(
        staff_id="staff_101",
        user_id="user_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        department_id=housekeeping_department.department_id,
        is_active=True,
    )

    staff_service.get_staff.return_value = current_staff

    result = department_authorization_policy.authorize_department_collection(
        actor=housekeeping_supervisor_actor,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )

    assert result == housekeeping_department.department_id



def test_inactive_staff_actor_is_rejected(
    department_authorization_policy,
    housekeeping_supervisor_actor,
    staff_service,
    tenant,
):
    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff_101",
        user_id="user_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        department_id=uuid4(),
        is_active=False,
    )

    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_collection(
            actor=housekeeping_supervisor_actor,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
        )

    department_authorization_policy.authorization_service.authorize.assert_not_called()



def test_actor_from_another_tenant_is_rejected(
    department_authorization_policy,
    tenant_admin_actor,
    tenant,
):
    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_collection(
            actor=tenant_admin_actor,
            business_id=tenant["business_id"],
            client_id="another_client",
        )

    department_authorization_policy.authorization_service.authorize.assert_not_called()


def test_invalid_actor_is_rejected(
    department_authorization_policy,
    tenant,
):
    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_collection(
            actor=object(),
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
        )



def test_staff_actor_with_mismatched_role_is_rejected(
    department_authorization_policy,
    housekeeping_supervisor_actor,
    staff_service,
    tenant,
):
    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff_101",
        user_id="user_101",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        role=StaffRole.RECEPTIONIST,
        department_id=uuid4(),
        is_active=True,
    )

    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_collection(
            actor=housekeeping_supervisor_actor,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
        )

    department_authorization_policy.authorization_service.authorize.assert_not_called()



def test_nonexistent_department_is_rejected(
    department_authorization_policy,
    tenant_admin_actor,
    housekeeping_department,
    department_repository,
    tenant,
):
    department_repository.get_by_id.return_value = None

    with pytest.raises(AuthorizationError):
        department_authorization_policy.authorize_department_action(
            actor=tenant_admin_actor,
            permission=Permission.DEPARTMENT_VIEW,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            target_department=housekeeping_department,
        )

    department_authorization_policy.authorization_service.authorize.assert_not_called()