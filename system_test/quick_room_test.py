from agent.role_permissions import get_permissions_for_role
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.permissions import Permission

roles = [
    TenantMembershipRole.MANAGER,
    StaffRole.FRONT_OFFICE_MANAGER,
    StaffRole.RECEPTIONIST,
    StaffRole.HOUSEKEEPING_SUPERVISOR,
    StaffRole.HOUSEKEEPING_ATTENDANT,
]

room_permissions = [
    Permission.ROOM_VIEW,
    Permission.ROOM_UPDATE_OCCUPANCY,
    Permission.ROOM_UPDATE_HOUSEKEEPING,
    Permission.ROOM_UPDATE_AVAILABILITY,
]

for role in roles:
    permissions = get_permissions_for_role(role)

    print(f"\n{role}:")
    for permission in room_permissions:
        print(
            f"{permission.value}: "
            f"{permission in permissions}"
        )