
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole


# ==========================================
# Tenant Administration Permissions
# ==========================================

TENANT_ADMIN_PERMISSIONS = frozenset({
    Permission.TENANT_MEMBERSHIP_VIEW,
    Permission.TENANT_MEMBERSHIP_GRANT,
    Permission.TENANT_MEMBERSHIP_REVOKE,
    Permission.TENANT_MEMBERSHIP_UPDATE_ROLE,
    Permission.TENANT_SETTINGS_VIEW,
    Permission.TENANT_SETTINGS_UPDATE,
})


# ==========================================
# Operational Permissions
# ==========================================

OPERATIONAL_PERMISSIONS = frozenset({

    # Room
    Permission.ROOM_CREATE,
    Permission.ROOM_VIEW,
    Permission.ROOM_UPDATE,
    Permission.ROOM_UPDATE_OCCUPANCY,
    Permission.ROOM_UPDATE_HOUSEKEEPING,
    Permission.ROOM_UPDATE_AVAILABILITY,

    Permission.ROOM_DEACTIVATE,

    # Staff
    Permission.STAFF_CREATE,
    Permission.STAFF_VIEW,
    Permission.STAFF_UPDATE,
    Permission.STAFF_DEACTIVATE,

    # Department
    Permission.DEPARTMENT_CREATE,
    Permission.DEPARTMENT_VIEW,
    Permission.DEPARTMENT_UPDATE,
    Permission.DEPARTMENT_DEACTIVATE,
    Permission.DEPARTMENT_ACTIVATE,

    # ==========================================
    # Location Permissions
    # ==========================================
    Permission.LOCATION_CREATE,
    Permission.LOCATION_VIEW,
    Permission.LOCATION_UPDATE,
    Permission.LOCATION_ACTIVATE,
    Permission.LOCATION_DEACTIVATE,

    # Work Assignment
    Permission.WORK_ASSIGNMENT_CREATE,
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_ASSIGN,
    Permission.WORK_ASSIGNMENT_REASSIGN,
    Permission.WORK_ASSIGNMENT_UPDATE,
    Permission.WORK_ASSIGNMENT_CANCEL,
    Permission.WORK_ASSIGNMENT_DESIGNATE_LEAD,

    # Operational Task
    Permission.OPERATIONAL_TASK_CREATE,
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_ASSIGN,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_COMPLETE,
    Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
    Permission.OPERATIONAL_TASK_CANCEL,
    Permission.OPERATIONAL_TASK_VERIFY,
    Permission.OPERATIONAL_TASK_REJECT,

    # Task Scheduling
    Permission.TASK_SCHEDULE_CREATE,
    Permission.TASK_SCHEDULE_VIEW,
    Permission.TASK_SCHEDULE_UPDATE,
    Permission.TASK_SCHEDULE_RESCHEDULE,
    Permission.TASK_SCHEDULE_CANCEL,
    Permission.TASK_SCHEDULE_ACTIVATE,
    Permission.TASK_SCHEDULE_DEACTIVATE,
    Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,
    

    # Service Request
    Permission.SERVICE_REQUEST_VIEW,
    Permission.SERVICE_REQUEST_UPDATE,
    Permission.SERVICE_REQUEST_RESOLVE,
    Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
    Permission.SERVICE_REQUEST_CANCEL,
    Permission.SERVICE_REQUEST_SUBMIT_FOR_VERIFICATION,
    Permission.SERVICE_REQUEST_VERIFY,
    Permission.SERVICE_REQUEST_REJECT,



    # Staff
    Permission.STAFF_CREATE,
    Permission.STAFF_VIEW,
    Permission.STAFF_UPDATE,
    Permission.STAFF_ACTIVATE,
    Permission.STAFF_DEACTIVATE,
    Permission.STAFF_CHANGE_ROLE,
    Permission.STAFF_ASSIGN_DEPARTMENT,
})


# ==========================================
# Staff Role Permissions
# ==========================================

FRONT_OFFICE_MANAGER_PERMISSIONS = frozenset({

    # Room
    Permission.ROOM_CREATE,
    Permission.ROOM_VIEW,
    Permission.ROOM_UPDATE,
    Permission.ROOM_UPDATE_OCCUPANCY,
    Permission.ROOM_UPDATE_HOUSEKEEPING,
    Permission.ROOM_UPDATE_AVAILABILITY,

    Permission.ROOM_DEACTIVATE,

    # Staff
    Permission.STAFF_VIEW,

    # Department
    Permission.DEPARTMENT_VIEW,


    Permission.LOCATION_CREATE,
    Permission.LOCATION_VIEW,
    Permission.LOCATION_UPDATE,
    Permission.LOCATION_ACTIVATE,
    Permission.LOCATION_DEACTIVATE,

    

    # Work Assignment
    Permission.WORK_ASSIGNMENT_CREATE,
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_ASSIGN,
    Permission.WORK_ASSIGNMENT_REASSIGN,
    Permission.WORK_ASSIGNMENT_UPDATE,
    Permission.WORK_ASSIGNMENT_CANCEL,
    Permission.WORK_ASSIGNMENT_DESIGNATE_LEAD,

    # Operational Task
    Permission.OPERATIONAL_TASK_CREATE,
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_ASSIGN,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_COMPLETE,
    Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
    Permission.OPERATIONAL_TASK_CANCEL,

    # Task Scheduling
    Permission.TASK_SCHEDULE_CREATE,
    Permission.TASK_SCHEDULE_VIEW,
    Permission.TASK_SCHEDULE_UPDATE,
    Permission.TASK_SCHEDULE_RESCHEDULE,
    Permission.TASK_SCHEDULE_CANCEL,
    Permission.TASK_SCHEDULE_ACTIVATE,
    Permission.TASK_SCHEDULE_DEACTIVATE,
    Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,

    # Service Request
    Permission.SERVICE_REQUEST_VIEW,
    Permission.SERVICE_REQUEST_UPDATE,
    Permission.SERVICE_REQUEST_RESOLVE,
    Permission.SERVICE_REQUEST_CANCEL,
})


RECEPTIONIST_PERMISSIONS = frozenset({


    # Room
    Permission.ROOM_VIEW,
    Permission.ROOM_UPDATE_OCCUPANCY,

    # Department
    Permission.DEPARTMENT_VIEW,

    Permission.LOCATION_VIEW,

    # Work Assignment
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_UPDATE,

    # Operational Task
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_START,
    Permission.OPERATIONAL_TASK_COMPLETE,

    # Task Scheduling
    Permission.TASK_SCHEDULE_VIEW,

    # Service Request
    Permission.SERVICE_REQUEST_VIEW,
    Permission.SERVICE_REQUEST_UPDATE,
    Permission.SERVICE_REQUEST_RESOLVE,
    Permission.SERVICE_REQUEST_CANCEL,
})


HOUSEKEEPING_SUPERVISOR_PERMISSIONS = frozenset({

    # Room
    Permission.ROOM_VIEW,
    Permission.ROOM_UPDATE_HOUSEKEEPING,

    # Staff
    Permission.STAFF_VIEW,

    # Department
    Permission.DEPARTMENT_VIEW,

    Permission.LOCATION_VIEW,

    # Work Assignment
    Permission.WORK_ASSIGNMENT_CREATE,
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_ASSIGN,
    Permission.WORK_ASSIGNMENT_REASSIGN,
    Permission.WORK_ASSIGNMENT_UPDATE,
    Permission.WORK_ASSIGNMENT_CANCEL,
    Permission.WORK_ASSIGNMENT_DESIGNATE_LEAD,

    # Operational Task
    Permission.OPERATIONAL_TASK_CREATE,
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_ASSIGN,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_COMPLETE,
    Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
    Permission.OPERATIONAL_TASK_CANCEL,
    Permission.OPERATIONAL_TASK_VERIFY,
    Permission.OPERATIONAL_TASK_REJECT,

    # Task Scheduling
    Permission.TASK_SCHEDULE_CREATE,
    Permission.TASK_SCHEDULE_VIEW,
    Permission.TASK_SCHEDULE_UPDATE,
    Permission.TASK_SCHEDULE_RESCHEDULE,
    Permission.TASK_SCHEDULE_CANCEL,
    Permission.TASK_SCHEDULE_ACTIVATE,
    Permission.TASK_SCHEDULE_DEACTIVATE,
    Permission.TASK_SCHEDULE_OCCURRENCE_RETRY,

    # Service Request
    Permission.SERVICE_REQUEST_VIEW,
    Permission.SERVICE_REQUEST_UPDATE,
    Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
    Permission.SERVICE_REQUEST_CANCEL,
    Permission.SERVICE_REQUEST_VERIFY,
    Permission.SERVICE_REQUEST_REJECT,
})


HOUSEKEEPING_ATTENDANT_PERMISSIONS = frozenset({

    # Room
    Permission.ROOM_VIEW,

    # Department
    Permission.DEPARTMENT_VIEW,

    Permission.LOCATION_VIEW,

    # Work Assignment
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_UPDATE,

    # Operational Task
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_START,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_COMPLETE,
    Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,

    # Task Scheduling
    Permission.TASK_SCHEDULE_VIEW,

    Permission.SERVICE_REQUEST_SUBMIT_FOR_VERIFICATION,
})


DEPARTMENT_STAFF_PERMISSIONS = frozenset({

    # Department
    Permission.DEPARTMENT_VIEW,

    # Work Assignment
    Permission.WORK_ASSIGNMENT_VIEW,
    Permission.WORK_ASSIGNMENT_UPDATE,

    # Operational Task
    Permission.OPERATIONAL_TASK_VIEW,
    Permission.OPERATIONAL_TASK_START,
    Permission.OPERATIONAL_TASK_UPDATE,
    Permission.OPERATIONAL_TASK_COMPLETE,
    Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,

    # Task Scheduling
    Permission.TASK_SCHEDULE_VIEW,
})


# ==========================================
# Centralized Role-Permission Registry
# ==========================================

ROLE_PERMISSIONS = {

    # Tenant Membership Roles
    TenantMembershipRole.TENANT_ADMIN: (
        OPERATIONAL_PERMISSIONS | TENANT_ADMIN_PERMISSIONS
    ),

    TenantMembershipRole.MANAGER: OPERATIONAL_PERMISSIONS,

    # Staff Roles
    StaffRole.FRONT_OFFICE_MANAGER: FRONT_OFFICE_MANAGER_PERMISSIONS,

    StaffRole.RECEPTIONIST: RECEPTIONIST_PERMISSIONS,

    StaffRole.HOUSEKEEPING_SUPERVISOR: (
        HOUSEKEEPING_SUPERVISOR_PERMISSIONS
    ),

    StaffRole.HOUSEKEEPING_ATTENDANT: (
        HOUSEKEEPING_ATTENDANT_PERMISSIONS
    ),

    StaffRole.DEPARTMENT_STAFF: DEPARTMENT_STAFF_PERMISSIONS,
}


# ==========================================
# Permission Lookup
# ==========================================

def get_permissions_for_role(role) -> frozenset[Permission]:
    """
    Return permissions explicitly granted to a role.

    Unknown or invalid roles receive no permissions.
    """

    if not isinstance(role, (StaffRole, TenantMembershipRole)):
        return frozenset()

    return ROLE_PERMISSIONS.get(role, frozenset())



