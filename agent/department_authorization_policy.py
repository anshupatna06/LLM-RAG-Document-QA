from uuid import UUID

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationService
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.staff_service import StaffService
from agent.staff_repository import InMemoryStaffRepository



class DepartmentAuthorizationPolicy:
    """
    Enforces authorization rules for Department-related operations.

    AuthorizationService handles role-based permission checks.

    This policy handles:
        - Actor identity validation
        - Tenant isolation
        - Department resource validation
        - Department-specific access scope
    """

    DEPARTMENT_PERMISSIONS = frozenset({
        Permission.DEPARTMENT_CREATE,
        Permission.DEPARTMENT_VIEW,
        Permission.DEPARTMENT_UPDATE,
        Permission.DEPARTMENT_DEACTIVATE,
        Permission.DEPARTMENT_ACTIVATE,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_repository: InMemoryStaffRepository,
        department_repository,
    ):
        self.authorization_service = authorization_service
        self.staff_repository = staff_repository
        self.department_repository = department_repository

    # --------------------------------------------------
    # INDIVIDUAL DEPARTMENT AUTHORIZATION
    # --------------------------------------------------

    def authorize_department_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        business_id: str,
        client_id: str,
        target_department=None,
    ) -> None:

        # 1. Validate actor.
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # 2. Validate permission.
        if (
            not isinstance(permission, Permission)
            or permission not in self.DEPARTMENT_PERMISSIONS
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

        # 5. Validate supported actor types.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # 6. Validate target requirement.
        if permission == Permission.DEPARTMENT_CREATE:
            if target_department is not None:
                raise AuthorizationError()
        else:
            if target_department is None:
                raise AuthorizationError()

        # 7. Validate Staff identity and role restrictions.
        current_staff = None

        if actor.actor_type == ActivityActorType.STAFF:

            current_staff = self._validate_staff_actor(
                actor=actor,
                business_id=business_id,
                client_id=client_id,
            )

            # Staff actors can only view departments.
            if permission != Permission.DEPARTMENT_VIEW:
                raise AuthorizationError()

        # 8. Validate the current target department.
        if target_department is not None:

            current_department = self._get_current_department(
                target_department=target_department,
                business_id=business_id,
                client_id=client_id,
            )

            # Housekeeping Supervisors can only access
            # their assigned department.
            if (
                current_staff is not None
                and current_staff.role
                == StaffRole.HOUSEKEEPING_SUPERVISOR
            ):
                if (
                    current_staff.department_id
                    != current_department.department_id
                ):
                    raise AuthorizationError()

        # 9. Delegate role-based permission checking.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        return None

    # --------------------------------------------------
    # DEPARTMENT COLLECTION AUTHORIZATION
    # --------------------------------------------------

    def authorize_department_collection(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> UUID | None:
        """
        Authorize access to the Department collection.

        Returns:
            None:
                Tenant-wide department access.

            UUID:
                Department-specific access.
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

        # 3. Validate actor tenant scope.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # 4. Validate supported actor types.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        allowed_department_id = None

        # 5. Validate current Staff identity.
        if actor.actor_type == ActivityActorType.STAFF:

            current_staff = self._validate_staff_actor(
                actor=actor,
                business_id=business_id,
                client_id=client_id,
            )

            if (
                current_staff.role
                == StaffRole.HOUSEKEEPING_SUPERVISOR
            ):
                allowed_department_id = current_staff.department_id

        # 6. Check Department viewing permission.
        self.authorization_service.authorize(
            actor=actor,
            permission=Permission.DEPARTMENT_VIEW,
            business_id=business_id,
            client_id=client_id,
        )

        return allowed_department_id

    # --------------------------------------------------
    # STAFF ACTOR VALIDATION
    # --------------------------------------------------

    def _validate_staff_actor(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ):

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

    # --------------------------------------------------
    # DEPARTMENT RESOURCE VALIDATION
    # --------------------------------------------------

    def _get_current_department(
        self,
        *,
        target_department,
        business_id: str,
        client_id: str,
    ):

        department_id = getattr(
            target_department,
            "department_id",
            None,
        )

        if not isinstance(department_id, UUID):
            raise AuthorizationError()

        current_department = self.department_repository.get_by_id(
            department_id,
            business_id,
            client_id,
        )

        if (
            current_department is None
            or current_department.department_id != department_id
            or current_department.business_id != business_id
            or current_department.client_id != client_id
        ):
            raise AuthorizationError()

        return current_department