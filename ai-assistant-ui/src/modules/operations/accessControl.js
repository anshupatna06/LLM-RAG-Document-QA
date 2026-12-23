
/*
 * Workspace presentation is derived from the authenticated
 * association returned by the backend.
 *
 * These labels do not grant permissions.
 */

const WORKSPACE_PROFILES = {
  "tenant_member:tenant_admin": {
    key: "tenant_admin",
    title: "Tenant Administrator",
  },

  "tenant_member:manager": {
    key: "manager",
    title: "Manager",
  },

  "staff:front_office_manager": {
    key: "front_office_manager",
    title: "Front Office Manager",
  },

  "staff:receptionist": {
    key: "receptionist",
    title: "Receptionist",
  },

  "staff:housekeeping_supervisor": {
    key: "housekeeping_supervisor",
    title: "Supervisor",
  },

  "staff:housekeeping_attendant": {
    key: "staff",
    title: "Staff",
  },

  "staff:department_staff": {
    key: "staff",
    title: "Staff",
  },
};


export function getWorkspaceProfile(association) {
  if (!association) {
    return {
      key: "unknown",
      title: "Operations Workspace",
    };
  }

  const identityKey =
    `${association.actor_type}:${association.role}`;

  return (
    WORKSPACE_PROFILES[identityKey] ?? {
      key: "unknown",
      title: "Operations Workspace",
    }
  );
}


/*
 * Check one permission returned by the backend.
 */
export function hasPermission(association, permission) {
  return (
    Array.isArray(association?.permissions) &&
    association.permissions.includes(permission)
  );
}


/*
 * Check whether the association has at least one
 * permission from a requested set.
 */
export function hasAnyPermission(association, permissions) {
  return permissions.some((permission) =>
    hasPermission(association, permission)
  );
}


/*
 * Navigation visibility is capability-based.
 *
 * An item may be visible but not yet implemented.
 * In that case it appears as "Soon" and cannot be opened.
 */
export function getNavigationItems(association) {
  const candidates = [
    {
      id: "overview",
      label: "Overview",
      short: "OV",
      section: "workspace",
      implemented: true,
      requiredAny: [],
    },

    {
      id: "service_requests",
      label: "Service Requests",
      short: "SR",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "service_request.view",
      ],
    },

    {
      id: "rooms",
      label: "Rooms",
      short: "RM",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "room.view",
      ],
    },

    {
      id: "tasks",
      label: "Tasks",
      short: "TK",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "operational_task.view"
      ],
    },

    {
      id: "staff_tasks",
      label: "My Tasks",
      short: "MT",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "work_assignment.view",
      ],
    },

    {
      id: "schedules",
      label: "Schedules",
      short: "SC",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "task_schedule.view",
      ],
    },


    {
      id: "schedule_occurrences",
      label: "Occurrences",
      short: "OC",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "task_schedule.view",
      ],
    },

    {
      id: "tenant_administration",
      label: "Tenant Administration",
      short: "TA",
      section: "administration",
      implemented: false,
      requiredAny: [
        "tenant_membership.view",
        "tenant_settings.view",
      ],
    },


    {
      id: "departments",
      label: "Departments",
      short: "DP",
      section: "workspace",
      implemented: true,
      requiredAny: ["department.view"],
    },


    {
      id: "locations",
      label: "Locations",
      short: "LC",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "location.view",
      ],
    },


    {
      id: "staff",
      label: "Staff",
      short: "ST",
      section: "workspace",
      implemented: true,
      requiredAny: [
        "staff.view",
      ],
    },

    {
      id: "activity",
      label: "Activity History",
      short: "AC",
      section: "administration",
      implemented: false,
      requiredAny: [
        "activity_log.view",
      ],
    },
  ];

  return candidates.filter((item) =>
    item.requiredAny.length === 0 ||
    hasAnyPermission(association, item.requiredAny)
  );
}
