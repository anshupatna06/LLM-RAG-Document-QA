
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import (
    AuthorizationError,
    AuthorizationService,
)
from agent.permissions import Permission


class WorkAssignmentAuthorizationPolicy:
    """
    Resource-level authorization for Work Assignments.

    AuthorizationService handles role permissions and tenant scope.
    This policy validates the actor's current Staff identity when
    the actor is operating in a Staff capacity.
    """

    ASSIGNMENT_PERMISSIONS = frozenset({
        Permission.WORK_ASSIGNMENT_CREATE,
        Permission.WORK_ASSIGNMENT_VIEW,
        Permission.WORK_ASSIGNMENT_ASSIGN,
        Permission.WORK_ASSIGNMENT_REASSIGN,
        Permission.WORK_ASSIGNMENT_UPDATE,
        Permission.WORK_ASSIGNMENT_CANCEL,
        Permission.WORK_ASSIGNMENT_DESIGNATE_LEAD,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_service,
    ):
        self.authorization_service = authorization_service
        self.staff_service = staff_service

    def authorize_assignment_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        task,
    ) -> None:
        """
        Authorize an actor to perform an operation on assignments
        belonging to an OperationalTask.
        """

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if actor.actor_type not in (
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        ):
            raise AuthorizationError()

        if permission not in self.ASSIGNMENT_PERMISSIONS:
            raise AuthorizationError()

        # Validate trusted task tenant identity.
        business_id = getattr(task, "business_id", None)
        client_id = getattr(task, "client_id", None)

        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        # Actor must belong to the task's tenant.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # Enforce centralized role permissions and tenant scope.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        # Staff actors must still have a valid active Staff identity.
        if actor.actor_type == ActivityActorType.STAFF:
            staff = self.staff_service.get_staff(
                staff_id=actor.staff_id,
                business_id=business_id,
                client_id=client_id,
            )

            self._validate_staff_identity(
                actor=actor,
                staff=staff,
                business_id=business_id,
                client_id=client_id,
            )

        # Tenant Member actors are expected to come from the trusted
        # ActorResolutionService after resolving an active membership.

        return None

    @staticmethod
    def _validate_staff_identity(
        *,
        actor: ActorContext,
        staff,
        business_id: str,
        client_id: str,
    ) -> None:

        if staff is None:
            raise AuthorizationError()

        if not staff.is_active:
            raise AuthorizationError()

        if staff.staff_id != actor.staff_id:
            raise AuthorizationError()

        if staff.user_id != actor.user_id:
            raise AuthorizationError()

        if (
            staff.business_id != business_id
            or staff.client_id != client_id
        ):
            raise AuthorizationError()

        if staff.role != actor.staff_role:
            raise AuthorizationError()
