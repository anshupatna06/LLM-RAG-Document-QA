from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import (
    AuthorizationError,
    AuthorizationService,
)
from agent.permissions import Permission
from uuid import UUID
from agent.staff_repository import InMemoryStaffRepository

from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole


class StaffAuthorizationPolicy:
    """
    Enforces authorization rules for Staff-related operations.

    AuthorizationService handles role-based permission checks.
    This policy handles Staff-specific identity and resource scope.
    """

    STAFF_PERMISSIONS = frozenset({
        Permission.STAFF_CREATE,
        Permission.STAFF_VIEW,
        Permission.STAFF_UPDATE,
        Permission.STAFF_ACTIVATE,
        Permission.STAFF_DEACTIVATE,
        Permission.STAFF_CHANGE_ROLE,
        Permission.STAFF_ASSIGN_DEPARTMENT,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_repository: InMemoryStaffRepository,
    ):
        self.authorization_service = authorization_service
        self.staff_repository = staff_repository

    def authorize_staff_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        business_id: str,
        client_id: str,
        target_staff=None,
    ) -> None:
        """
        Authorize a Staff operation within a tenant.

        target_staff:
            The Staff record being accessed or modified.
            It must be None for STAFF_CREATE.

        Raises:
            AuthorizationError: If authorization or resource scope
            validation fails.
        """

        # 1. Validate actor.
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # 2. Validate permission.
        if (
            not isinstance(permission, Permission)
            or permission not in self.STAFF_PERMISSIONS
        ):
            raise AuthorizationError()

        # 3. Validate tenant identifiers.
        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        business_id = business_id.strip()
        client_id = client_id.strip()

        # 4. Validate actor tenant scope.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # 5. Only explicitly supported actor types are allowed.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # 6. Validate whether a target Staff record is required.
        if permission == Permission.STAFF_CREATE:
            if target_staff is not None:
                raise AuthorizationError()
        else:
            if target_staff is None:
                raise AuthorizationError()

        # 7. Staff actors must have a current, active Staff identity.
        if actor.actor_type == ActivityActorType.STAFF:
            self._validate_staff_actor(
                actor=actor,
                business_id=business_id,
                client_id=client_id,
            )

            # Staff actors cannot perform Staff management operations.
            if permission != Permission.STAFF_VIEW:
                raise AuthorizationError()

        # 8. Delegate role-based permission checking.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        # 9. Apply resource-specific restrictions.
        if target_staff is not None:
            self._validate_target_staff(
                actor=actor,
                permission=permission,
                target_staff=target_staff,
                business_id=business_id,
                client_id=client_id,
            )

        return None


    
    def authorize_staff_collection(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
        department_id: UUID | None = None,
    ) -> None:
        """
        Authorize access to a Staff collection.

        Tenant Admin, Manager:
            Can list all Staff and department Staff.

        Front Office Manager:
            Can list all Staff and department Staff.

        Housekeeping Supervisor:
            Can list only Staff belonging to their own department.

        Other Staff roles:
            Cannot list Staff collections.
        """

        # 1. Validate actor.
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # 2. Validate tenant identifiers.
        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        business_id = business_id.strip()
        client_id = client_id.strip()

        # 3. Validate optional department identifier.
        if department_id is not None and not isinstance(department_id, UUID):
            raise AuthorizationError()

        # 4. Validate actor tenant scope.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # 5. Only supported actor types are allowed.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # 6. Resolve the actor's authority.
        if actor.actor_type == ActivityActorType.TENANT_MEMBER:

            tenant_role = getattr(
                actor,
                "tenant_membership_role",
                None,
            )

            allowed_tenant_roles = {
                TenantMembershipRole.TENANT_ADMIN,
                TenantMembershipRole.MANAGER,
            }

            if tenant_role not in allowed_tenant_roles:
                raise AuthorizationError()

        else:
            # Revalidate the current Staff identity.
            current_staff = self._validate_staff_actor(
                actor=actor,
                business_id=business_id,
                client_id=client_id,
            )

            # Front Office Manager has tenant-level listing authority.
            if current_staff.role == StaffRole.FRONT_OFFICE_MANAGER:
                pass

            # Housekeeping Supervisor is restricted to their department.
            elif current_staff.role == StaffRole.HOUSEKEEPING_SUPERVISOR:

                # A supervisor cannot request a tenant-wide listing.
                if department_id is None:
                    raise AuthorizationError()

                # A supervisor cannot access another department.
                if current_staff.department_id != department_id:
                    raise AuthorizationError()

            else:
                raise AuthorizationError()

        # 7. Verify the role's underlying STAFF_VIEW permission.
        self.authorization_service.authorize(
            actor=actor,
            permission=Permission.STAFF_VIEW,
            business_id=business_id,
            client_id=client_id,
        )

        return None



    
    def _validate_staff_actor(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ):
        """
        Revalidate the acting Staff identity against current records.

        Returns:
            The current, verified StaffRecord.
        """

        if not actor.staff_id:
            raise AuthorizationError()

        current_staff = self.staff_repository.get_by_id(
            staff_id=actor.staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        if (
            current_staff is None
            or not current_staff.is_active
            or current_staff.staff_id != actor.staff_id
            or current_staff.user_id != actor.user_id
            or current_staff.business_id != business_id
            or current_staff.client_id != client_id
            or current_staff.role != actor.staff_role
        ):
            raise AuthorizationError()

        return current_staff

        

    def _validate_target_staff(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        target_staff,
        business_id: str,
        client_id: str,
    ) -> None:

        target_staff_id = getattr(target_staff, "staff_id", None)

        if not isinstance(target_staff_id, str) or not target_staff_id.strip():
            raise AuthorizationError()

        current_target = self.staff_repository.get_by_id(
            staff_id=target_staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        if (
            current_target is None
            or current_target.business_id != business_id
            or current_target.client_id != client_id
        ):
            raise AuthorizationError()

        if actor.actor_type == ActivityActorType.STAFF:
            if (
                permission != Permission.STAFF_VIEW
                or actor.staff_id != current_target.staff_id
            ):
                raise AuthorizationError()

        return None