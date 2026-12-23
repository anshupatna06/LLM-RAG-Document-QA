
from agent.activity_logs import ActivityActorType
from agent.authorization_service import (
    AuthorizationError,
    AuthorizationService,
)
from agent.permissions import Permission
from agent.actor_context import ActorContext

class OperationalTaskAuthorizationPolicy:
    """
    Resource-level authorization for Operational Tasks.

    AuthorizationService handles role permissions and tenant scope.
    This policy handles task assignment and department-level authority.
    """

    WORKER_PERMISSIONS = frozenset({
        Permission.OPERATIONAL_TASK_START,
        Permission.OPERATIONAL_TASK_UPDATE,
        Permission.OPERATIONAL_TASK_COMPLETE,
        Permission.OPERATIONAL_TASK_SUBMIT_FOR_VERIFICATION,
    })

    VERIFICATION_PERMISSIONS = frozenset({
        Permission.OPERATIONAL_TASK_VERIFY,
        Permission.OPERATIONAL_TASK_REJECT,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_service,
        work_assignment_repository,
    ):
        self.authorization_service = authorization_service
        self.staff_service = staff_service
        self.work_assignment_repository = work_assignment_repository

    def authorize_task_action(
        self,
        actor,
        permission: Permission,
        task,
    ) -> None:
        """
        Authorize an actor to perform an operation on a task.

        The supplied task must be a trusted record retrieved by the
        application within the actor's authorized tenant.
        """

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if actor.actor_type != ActivityActorType.STAFF:
            raise AuthorizationError()

        if not isinstance(permission, Permission):
            raise AuthorizationError()

        if permission not in (
            self.WORKER_PERMISSIONS
            | self.VERIFICATION_PERMISSIONS
        ):
            raise AuthorizationError()

        # Validate that the task has the required tenant identity.
        business_id = getattr(task, "business_id", None)
        client_id = getattr(task, "client_id", None)

        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        # The actor's trusted tenant context must match the task.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # First enforce centralized role permissions and tenant scope.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        # Resolve the current Staff record rather than trusting
        # role or department information from the request.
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

        if permission in self.WORKER_PERMISSIONS:
            self._authorize_worker_operation(
                staff=staff,
                task=task,
                business_id=business_id,
                client_id=client_id,
            )

        elif permission in self.VERIFICATION_PERMISSIONS:
            self._authorize_verification(
                staff=staff,
                task=task,
            )

        return None


    def authorize_task_creation(
        self,
        *,
        actor,
        permission,
        business_id,
        client_id,
    ):
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # Both staff and tenant members can potentially
        # create operational tasks.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # Only this specific permission is accepted.
        if permission != Permission.OPERATIONAL_TASK_CREATE:
            raise AuthorizationError()

        # Centralized role-permission and tenant validation.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        # Staff actors require an additional active Staff identity check.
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

        # Tenant members must come from the trusted
        # ActorResolutionService with an active membership.
        elif actor.actor_type == ActivityActorType.TENANT_MEMBER:

            if (
                not actor.tenant_membership_id
                or actor.tenant_membership_role is None
            ):
                raise AuthorizationError()

        return None



    def authorize_service_request_task_creation(
        self,
        *,
        actor,
        request
        ):
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER
        }:
            raise AuthorizationError()

        if (
            actor.business_id != request.business_id
            or actor.client_id != request.client_id
        ):
            raise AuthorizationError()

        self.authorization_service.authorize(
            actor=actor,
            permission=Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
            business_id=request.business_id,
            client_id=request.client_id
        )

        if actor.actor_type == ActivityActorType.STAFF:

            staff = self.staff_service.get_staff(
                staff_id=actor.staff_id,
                business_id=request.business_id,
                client_id=request.client_id
            )

            self._validate_staff_identity(
                actor=actor,
                staff=staff,
                business_id=request.business_id,
                client_id=request.client_id
            )


    def authorize_task_collection(
        self,
        *,
        actor,
        permission: Permission,
        business_id: str,
        client_id: str,
    ):
        """
        Authorize tenant-wide or department-scoped task collection access.

        Returns:
            None: tenant member may see all tasks in the tenant.
            UUID: staff member may see tasks in this department only.
        """

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        if permission != Permission.OPERATIONAL_TASK_VIEW:
            raise AuthorizationError()

        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        business_id = business_id.strip()
        client_id = client_id.strip()

        # The actor's trusted tenant context must match the requested tenant.
        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        # Central role-based permission and tenant authorization.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        # Tenant members can access the authorized tenant collection.
        if actor.actor_type == ActivityActorType.TENANT_MEMBER:
            if (
                not actor.tenant_membership_id
                or actor.tenant_membership_role is None
            ):
                raise AuthorizationError()

            return None

        # Staff can only view tasks in their own department.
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

        return staff.department_id




    @staticmethod
    def _validate_staff_identity(
        actor,
        staff,
        business_id,
        client_id,
    ) -> None:

        if staff is None:
            raise AuthorizationError()

        if not staff.is_active:
            raise AuthorizationError()

        if staff.staff_id != actor.staff_id:
            raise AuthorizationError()

        # The Staff record must belong to the authenticated User.
        if staff.user_id != actor.user_id:
            raise AuthorizationError()

        if (
            staff.business_id != business_id
            or staff.client_id != client_id
        ):
            raise AuthorizationError()

        # Reject stale or inconsistent role information.
        if staff.role != actor.staff_role:
            raise AuthorizationError()

    def _authorize_worker_operation(
        self,
        staff,
        task,
        business_id,
        client_id,
    ) -> None:

        assignments = (
            self.work_assignment_repository.list_by_task(
                task_id=task.task_id,
                business_id=business_id,
                client_id=client_id,
            )
        )

        has_active_assignment = any(
            assignment.staff_id == staff.staff_id
            and assignment.task_id == task.task_id
            and assignment.removed_at is None
            for assignment in assignments
        )

        if not has_active_assignment:
            raise AuthorizationError()

    @staticmethod
    def _authorize_verification(
        staff,
        task,
    ) -> None:

        # The supervisor must belong to the task's department.
        if staff.department_id != task.department_id:
            raise AuthorizationError()

        # Department-level verification authority.
        # The current rule permits all active Housekeeping Supervisors.
        role_value = getattr(staff.role, "value", staff.role)

        if role_value != "housekeeping_supervisor":
            raise AuthorizationError()
