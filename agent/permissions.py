
from enum import Enum


class Permission(str, Enum):

    # ==========================================
    # Tenant Administration Permissions
    # ==========================================

    TENANT_MEMBERSHIP_VIEW = "tenant_membership.view"
    TENANT_MEMBERSHIP_GRANT = "tenant_membership.grant"
    TENANT_MEMBERSHIP_REVOKE = "tenant_membership.revoke"
    TENANT_MEMBERSHIP_UPDATE_ROLE = "tenant_membership.update_role"

    TENANT_SETTINGS_VIEW = "tenant_settings.view"
    TENANT_SETTINGS_UPDATE = "tenant_settings.update"



    
    # ==========================================
    # Room Permissions
    # ==========================================

    ROOM_CREATE = "room.create"
    ROOM_VIEW = "room.view"
    ROOM_UPDATE = "room.update"

    # Independent room status permissions
    ROOM_UPDATE_OCCUPANCY = "room.update_occupancy"
    ROOM_UPDATE_HOUSEKEEPING = "room.update_housekeeping"
    ROOM_UPDATE_AVAILABILITY = "room.update_availability"

    ROOM_DEACTIVATE = "room.deactivate"



    # ==========================================
    # Staff Permissions
    # ==========================================

    STAFF_CREATE = "staff.create"
    STAFF_VIEW = "staff.view"
    STAFF_UPDATE = "staff.update"
    STAFF_ACTIVATE = "staff.activate"
    STAFF_DEACTIVATE = "staff.deactivate"
    STAFF_CHANGE_ROLE = "staff.change_role"
    STAFF_ASSIGN_DEPARTMENT = "staff.assign_department"


    # ==========================================
    # Department Permissions
    # ==========================================

    DEPARTMENT_CREATE = "department.create"
    DEPARTMENT_VIEW = "department.view"
    DEPARTMENT_UPDATE = "department.update"
    DEPARTMENT_DEACTIVATE = "department.deactivate"
    DEPARTMENT_ACTIVATE = "department.activate"

    # ==========================================
    # Work Assignment Permissions
    # ==========================================

    WORK_ASSIGNMENT_CREATE = "work_assignment.create"
    WORK_ASSIGNMENT_VIEW = "work_assignment.view"
    WORK_ASSIGNMENT_ASSIGN = "work_assignment.assign"
    WORK_ASSIGNMENT_REASSIGN = "work_assignment.reassign"
    WORK_ASSIGNMENT_UPDATE = "work_assignment.update"
    WORK_ASSIGNMENT_CANCEL = "work_assignment.cancel"
    WORK_ASSIGNMENT_DESIGNATE_LEAD = "work_assignment:designate_lead"


    # ==========================================
    # Location Permissions
    # ==========================================
    LOCATION_CREATE = "location.create"
    LOCATION_VIEW = "location.view"
    LOCATION_UPDATE = "location.update"
    LOCATION_ACTIVATE = "location.activate"
    LOCATION_DEACTIVATE = "location.deactivate"


    # ==========================================
    # Operational Task Permissions
    # ==========================================

    OPERATIONAL_TASK_CREATE = "operational_task.create"
    OPERATIONAL_TASK_VIEW = "operational_task.view"
    OPERATIONAL_TASK_START = "operational_task.start"
    OPERATIONAL_TASK_ASSIGN = "operational_task.assign"
    OPERATIONAL_TASK_UPDATE = "operational_task.update"
    OPERATIONAL_TASK_COMPLETE = "operational_task.complete"
    OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION = (
        "operational_task.submit_for_verification"
    )
    OPERATIONAL_TASK_CANCEL = "operational_task.cancel"
    OPERATIONAL_TASK_VERIFY = "operational_task.verify"
    OPERATIONAL_TASK_REJECT = "operational_task.reject"


    # ==========================================
    # Task Scheduling Permissions
    # ==========================================

    TASK_SCHEDULE_CREATE = "task_schedule.create"
    TASK_SCHEDULE_VIEW = "task_schedule.view"
    TASK_SCHEDULE_UPDATE = "task_schedule.update"
    TASK_SCHEDULE_RESCHEDULE = "task_schedule.reschedule"
    TASK_SCHEDULE_CANCEL = "task_schedule.cancel"
    TASK_SCHEDULE_ACTIVATE = "task_schedule.activate"
    TASK_SCHEDULE_DEACTIVATE = "task_schedule.deactivate"
    TASK_SCHEDULE_OCCURRENCE_RETRY = "task_schedule_occurrence.retry"


    # ==========================================
    # Service Request Permissions
    # ==========================================

    SERVICE_REQUEST_VIEW = "service_request.view"
    SERVICE_REQUEST_UPDATE = "service_request.update"
    SERVICE_REQUEST_RESOLVE = "service_request.resolve"
    SERVICE_REQUEST_CANCEL = "service_request.cancel"
    SERVICE_REQUEST_CREATE_OPERATIONAL_TASK = (
        "service_request.create_operational_task"
    )
    SERVICE_REQUEST_SUBMIT_FOR_VERIFICATION = (
        "service_request.submit_for_verification"
    )
    SERVICE_REQUEST_VERIFY = "service_request.verify"
    SERVICE_REQUEST_REJECT = "service_request.reject"
