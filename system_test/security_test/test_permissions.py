
import pytest

from agent.permissions import Permission


def test_all_permissions_have_unique_values():
    values = [permission.value for permission in Permission]

    assert len(values) == len(set(values))


def test_all_permission_values_follow_resource_action_convention():
    for permission in Permission:
        parts = permission.value.split(".")

        assert len(parts) == 2
        assert parts[0]
        assert parts[1]


def test_permission_values_are_strings():
    for permission in Permission:
        assert isinstance(permission, str)
        assert isinstance(permission.value, str)


def test_room_permissions_exist():
    assert Permission.ROOM_CREATE.value == "room.create"
    assert Permission.ROOM_VIEW.value == "room.view"
    assert Permission.ROOM_UPDATE.value == "room.update"
    assert Permission.ROOM_DEACTIVATE.value == "room.deactivate"


def test_staff_permissions_exist():
    assert Permission.STAFF_CREATE.value == "staff.create"
    assert Permission.STAFF_VIEW.value == "staff.view"
    assert Permission.STAFF_UPDATE.value == "staff.update"
    assert Permission.STAFF_DEACTIVATE.value == "staff.deactivate"


def test_department_permissions_exist():
    assert Permission.DEPARTMENT_CREATE.value == "department.create"
    assert Permission.DEPARTMENT_VIEW.value == "department.view"
    assert Permission.DEPARTMENT_UPDATE.value == "department.update"
    assert Permission.DEPARTMENT_DEACTIVATE.value == "department.deactivate"


def test_work_assignment_permissions_exist():
    assert Permission.WORK_ASSIGNMENT_CREATE.value == "work_assignment.create"
    assert Permission.WORK_ASSIGNMENT_VIEW.value == "work_assignment.view"
    assert Permission.WORK_ASSIGNMENT_ASSIGN.value == "work_assignment.assign"
    assert Permission.WORK_ASSIGNMENT_REASSIGN.value == "work_assignment.reassign"
    assert Permission.WORK_ASSIGNMENT_UPDATE.value == "work_assignment.update"
    assert Permission.WORK_ASSIGNMENT_CANCEL.value == "work_assignment.cancel"


def test_operational_task_permissions_exist():
    assert Permission.OPERATIONAL_TASK_CREATE.value == "operational_task.create"
    assert Permission.OPERATIONAL_TASK_VIEW.value == "operational_task.view"
    assert Permission.OPERATIONAL_TASK_ASSIGN.value == "operational_task.assign"
    assert Permission.OPERATIONAL_TASK_UPDATE.value == "operational_task.update"
    assert Permission.OPERATIONAL_TASK_CANCEL.value == "operational_task.cancel"


def test_task_completion_verification_and_rejection_are_separate():
    complete = Permission.OPERATIONAL_TASK_COMPLETE
    verify = Permission.OPERATIONAL_TASK_VERIFY
    reject = Permission.OPERATIONAL_TASK_REJECT

    assert complete.value == "operational_task.complete"
    assert verify.value == "operational_task.verify"
    assert reject.value == "operational_task.reject"

    assert len({complete, verify, reject}) == 3


def test_task_scheduling_permissions_exist():
    assert Permission.TASK_SCHEDULE_CREATE.value == "task_schedule.create"
    assert Permission.TASK_SCHEDULE_VIEW.value == "task_schedule.view"
    assert Permission.TASK_SCHEDULE_UPDATE.value == "task_schedule.update"
    assert Permission.TASK_SCHEDULE_RESCHEDULE.value == "task_schedule.reschedule"
    assert Permission.TASK_SCHEDULE_CANCEL.value == "task_schedule.cancel"


def test_permission_can_be_compared_with_string():
    assert Permission.ROOM_CREATE == "room.create"
    assert Permission.OPERATIONAL_TASK_VERIFY == "operational_task.verify"


def test_permission_can_be_resolved_from_string():
    assert Permission("room.create") == Permission.ROOM_CREATE
    assert (
        Permission("operational_task.verify")
        == Permission.OPERATIONAL_TASK_VERIFY
    )


def test_unknown_permission_string_is_rejected():
    with pytest.raises(ValueError):
        Permission("room.delete")




def test_tenant_administration_permissions_exist():
    expected = {
        "tenant_membership.view",
        "tenant_membership.grant",
        "tenant_membership.revoke",
        "tenant_membership.update_role",
        "tenant_settings.view",
        "tenant_settings.update",
    }

    actual = {
        Permission.TENANT_MEMBERSHIP_VIEW.value,
        Permission.TENANT_MEMBERSHIP_GRANT.value,
        Permission.TENANT_MEMBERSHIP_REVOKE.value,
        Permission.TENANT_MEMBERSHIP_UPDATE_ROLE.value,
        Permission.TENANT_SETTINGS_VIEW.value,
        Permission.TENANT_SETTINGS_UPDATE.value,
    }

    assert actual == expected


def test_operational_task_submit_for_verification_permission_exists():
    assert (
        Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION.value
        == "operational_task.submit_for_verification"
    )


def test_service_request_permissions_exist():
    expected = {
        "service_request.view",
        "service_request.update",
        "service_request.resolve",
        "service_request.create_operational_task",
    }

    actual = {
        Permission.SERVICE_REQUEST_VIEW.value,
        Permission.SERVICE_REQUEST_UPDATE.value,
        Permission.SERVICE_REQUEST_RESOLVE.value,
        Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK.value,
    }

    assert actual == expected


def test_service_request_permissions_are_distinct_from_operational_task_permissions():
    service_request_permissions = {
        Permission.SERVICE_REQUEST_VIEW,
        Permission.SERVICE_REQUEST_UPDATE,
        Permission.SERVICE_REQUEST_RESOLVE,
        Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
    }

    operational_task_permissions = {
        permission
        for permission in Permission
        if permission.value.startswith("operational_task.")
    }

    assert service_request_permissions.isdisjoint(
        operational_task_permissions
    )


def test_all_new_permission_values_are_unique():
    values = [permission.value for permission in Permission]

    assert len(values) == len(set(values))
