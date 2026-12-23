
import pytest

from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.role_permissions import (
    get_permissions_for_role,
    ROLE_PERMISSIONS,
    OPERATIONAL_PERMISSIONS,
    TENANT_ADMIN_PERMISSIONS,
)
from agent.authorization_service import AuthorizationError

def test_tenant_admin_receives_operational_and_tenant_admin_permissions():
    permissions = get_permissions_for_role(
        TenantMembershipRole.TENANT_ADMIN
    )

    expected = OPERATIONAL_PERMISSIONS | TENANT_ADMIN_PERMISSIONS

    assert permissions == expected


def test_manager_receives_all_operational_permissions():
    permissions = get_permissions_for_role(
        TenantMembershipRole.MANAGER
    )

    assert permissions == OPERATIONAL_PERMISSIONS


def test_manager_does_not_receive_tenant_administration_permissions():
    permissions = get_permissions_for_role(
        TenantMembershipRole.MANAGER
    )

    assert permissions.isdisjoint(TENANT_ADMIN_PERMISSIONS)


def test_tenant_admin_receives_all_tenant_administration_permissions():
    permissions = get_permissions_for_role(
        TenantMembershipRole.TENANT_ADMIN
    )

    assert TENANT_ADMIN_PERMISSIONS.issubset(permissions)


def test_manager_and_tenant_admin_have_different_permissions():
    manager_permissions = get_permissions_for_role(
        TenantMembershipRole.MANAGER
    )

    admin_permissions = get_permissions_for_role(
        TenantMembershipRole.TENANT_ADMIN
    )

    assert manager_permissions != admin_permissions


def test_role_permission_registry_contains_all_configured_roles():
    expected_roles = {
        TenantMembershipRole.TENANT_ADMIN,
        TenantMembershipRole.MANAGER,
        StaffRole.FRONT_OFFICE_MANAGER,
        StaffRole.RECEPTIONIST,
        StaffRole.HOUSEKEEPING_SUPERVISOR,
        StaffRole.HOUSEKEEPING_ATTENDANT,
        StaffRole.DEPARTMENT_STAFF,
    }

    assert set(ROLE_PERMISSIONS.keys()) == expected_roles


@pytest.mark.parametrize(
    "unknown_role",
    [
        "tenant_admin",
        "manager",
        "unknown_role",
        None,
        123,
    ],
)
def test_unknown_or_invalid_role_receives_no_permissions(unknown_role):
    assert get_permissions_for_role(unknown_role) == frozenset()







@pytest.mark.parametrize(
    "role, expected_permissions, forbidden_permissions",
    [
        (
            StaffRole.FRONT_OFFICE_MANAGER,
            {
                Permission.ROOM_CREATE,
                Permission.WORK_ASSIGNMENT_ASSIGN,
                Permission.SERVICE_REQUEST_RESOLVE,
    
            },
            {
                Permission.TENANT_MEMBERSHIP_GRANT,
                Permission.OPERATIONAL_TASK_VERIFY,
                Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            },
        ),
        (
            StaffRole.RECEPTIONIST,
            {
                Permission.ROOM_VIEW,
                Permission.OPERATIONAL_TASK_VIEW,
                Permission.SERVICE_REQUEST_RESOLVE,
            },
            {
                Permission.ROOM_CREATE,
                Permission.OPERATIONAL_TASK_COMPLETE,
                Permission.OPERATIONAL_TASK_VERIFY,
                Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            },
        ),
        (
            StaffRole.HOUSEKEEPING_SUPERVISOR,
            {

                Permission.OPERATIONAL_TASK_VERIFY,
                Permission.OPERATIONAL_TASK_REJECT,
                Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            },
            {
                Permission.TENANT_MEMBERSHIP_GRANT,
                Permission.SERVICE_REQUEST_RESOLVE,
            },
        ),
        (
            StaffRole.HOUSEKEEPING_ATTENDANT,
            {
                Permission.OPERATIONAL_TASK_START,
                Permission.OPERATIONAL_TASK_COMPLETE,
                Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
                Permission.WORK_ASSIGNMENT_UPDATE,
            },
            {
                Permission.OPERATIONAL_TASK_VERIFY,
                Permission.OPERATIONAL_TASK_REJECT,
                Permission.SERVICE_REQUEST_RESOLVE,
                Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            },
        ),
        (
            StaffRole.DEPARTMENT_STAFF,
            {
                
                Permission.OPERATIONAL_TASK_COMPLETE,
                Permission.OPERATIONAL_TASK_START,
                Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
                Permission.WORK_ASSIGNMENT_UPDATE,
            },
            {
                Permission.OPERATIONAL_TASK_VERIFY,
                Permission.OPERATIONAL_TASK_REJECT,
                Permission.SERVICE_REQUEST_RESOLVE,
                Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            },
        ),
    ],
)
def test_staff_roles_receive_expected_permissions(
    role,
    expected_permissions,
    forbidden_permissions,
):
    permissions = get_permissions_for_role(role)

    assert permissions
    assert expected_permissions.issubset(permissions)
    assert permissions.isdisjoint(forbidden_permissions)



def test_returned_permissions_are_immutable():
    permissions = get_permissions_for_role(
        TenantMembershipRole.MANAGER
    )

    assert isinstance(permissions, frozenset)


def test_permission_registry_values_are_immutable():
    for permissions in ROLE_PERMISSIONS.values():
        assert isinstance(permissions, frozenset)


def test_all_registered_permissions_are_permission_enum_members():
    for permissions in ROLE_PERMISSIONS.values():
        assert all(
            isinstance(permission, Permission)
            for permission in permissions
        )





@pytest.mark.parametrize(
    "role",
    [
        StaffRole.HOUSEKEEPING_ATTENDANT,
        StaffRole.DEPARTMENT_STAFF,
    ],
)
def test_task_execution_roles_can_start_operational_tasks(role):
    permissions = get_permissions_for_role(role)

    assert Permission.OPERATIONAL_TASK_START in permissions


@pytest.mark.parametrize(
    "role",
    [
        StaffRole.FRONT_OFFICE_MANAGER,
        StaffRole.RECEPTIONIST,
        StaffRole.HOUSEKEEPING_SUPERVISOR,
    ],
)
def test_non_executing_roles_cannot_start_operational_tasks(role):
    permissions = get_permissions_for_role(role)

    assert Permission.OPERATIONAL_TASK_START not in permissions


