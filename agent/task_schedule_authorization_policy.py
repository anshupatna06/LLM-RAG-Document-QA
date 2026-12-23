
from uuid import UUID

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.authorization_service import AuthorizationError, AuthorizationService
from agent.permissions import Permission


class TaskScheduleAuthorizationPolicy:
    """
    Enforces authorization for tenant-scoped TaskSchedule operations.

    Validates the actor's current identity, delegates permission
    evaluation to AuthorizationService, and enforces TaskSchedule
    tenant isolation.
    """

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_service,
        tenant_membership_service,
        task_schedule_repository,
    ):
        self.authorization_service = authorization_service
        self.staff_service = staff_service
        self.tenant_membership_service = tenant_membership_service
        self.task_schedule_repository = task_schedule_repository

    # --------------------------------------
    # TENANT VALIDATION
    # --------------------------------------

    def _validate_tenant_ids(
        self,
        business_id: str,
        client_id: str,
    ) -> tuple[str, str]:

        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        return business_id.strip(), client_id.strip()

    # --------------------------------------
    # ACTOR IDENTITY VALIDATION
    # --------------------------------------

    # def validate_actor_identity(
    #     self,
    #     actor: ActorContext,
    #     business_id: str,
    #     client_id: str,
    # ) -> None:

    #     if not isinstance(actor, ActorContext):
    #         raise AuthorizationError()

    #     if actor.actor_type == ActivityActorType.STAFF:
    #         self._validate_staff_actor(
    #             actor=actor,
    #             business_id=business_id,
    #             client_id=client_id,
    #         )

    #     elif actor.actor_type == ActivityActorType.TENANT_MEMBER:
    #         self._validate_tenant_member_actor(
    #             actor=actor,
    #             business_id=business_id,
    #             client_id=client_id,
    #         )

    #     else:
    #         raise AuthorizationError()


    def validate_actor_identity(
        self,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:

        self._validate_tenant_ids(business_id, client_id)

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if (
            actor.business_id != business_id.strip()
            or actor.client_id != client_id.strip()
        ):
            raise AuthorizationError()

        if actor.actor_type == ActivityActorType.STAFF:
            self._validate_staff_actor(
                actor=actor,
                business_id=business_id.strip(),
                client_id=client_id.strip(),
            )

        elif actor.actor_type == ActivityActorType.TENANT_MEMBER:
            self._validate_tenant_member_actor(
                actor=actor,
                business_id=business_id.strip(),
                client_id=client_id.strip(),
            )

        else:
            raise AuthorizationError()

        return None

    def _validate_staff_actor(
        self,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:

        if (
            actor.staff_id is None
            or actor.user_id is None
            or actor.staff_role is None
        ):
            raise AuthorizationError()

        staff = self.staff_service.get_staff(
            staff_id=actor.staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        if staff is None or not staff.is_active:
            raise AuthorizationError()

        if (
            staff.staff_id != actor.staff_id
            or staff.user_id != actor.user_id
            or staff.business_id != business_id
            or staff.client_id != client_id
            or staff.role != actor.staff_role
        ):
            raise AuthorizationError()

    # def _validate_tenant_member_actor(
    #     self,
    #     actor: ActorContext,
    #     business_id: str,
    #     client_id: str,
    # ) -> None:

    #     if (
    #         actor.user_id is None
    #         or actor.tenant_membership_id is None
    #         or actor.tenant_membership_role is None
    #     ):
    #         raise AuthorizationError()

    #     membership = (
    #         self.tenant_membership_service.get_active_membership(
    #             user_id=actor.user_id,
    #             business_id=business_id,
    #             client_id=client_id,
    #         )
    #     )

    #     if membership is None or not membership.is_active:
    #         raise AuthorizationError()

    #     if (
    #         membership.membership_id != actor.tenant_membership_id
    #         or membership.user_id != actor.user_id
    #         or membership.business_id != business_id
    #         or membership.client_id != client_id
    #         or membership.role != actor.tenant_membership_role
    #     ):
    #         raise AuthorizationError()


    def _validate_tenant_member_actor(
        self,
        actor: ActorContext,
        business_id: str,
        client_id: str,
        ) -> None:

        print("\n===== TENANT MEMBER VALIDATION =====")

        print("Actor user_id:", actor.user_id)
        print("Actor membership_id:", actor.tenant_membership_id)
        print("Actor role:", actor.tenant_membership_role)

        if (
            actor.user_id is None
            or actor.tenant_membership_id is None
            or actor.tenant_membership_role is None
        ):
            print("FAILED: Actor identity fields missing")
            raise AuthorizationError()

        membership = self.tenant_membership_service.get_active_membership(
            user_id=actor.user_id,
            business_id=business_id,
            client_id=client_id,
        )

        if membership is None:
            print("FAILED: No active membership found")
            raise AuthorizationError()

        print("Stored membership ID:", membership.membership_id)
        print("Stored user ID:", membership.user_id)
        print("Stored business ID:", membership.business_id)
        print("Stored client ID:", membership.client_id)
        print("Stored role:", membership.role)
        print("Stored active:", membership.is_active)

        checks = {
            "membership_id": membership.membership_id == actor.tenant_membership_id,
            "user_id": membership.user_id == actor.user_id,
            "business_id": membership.business_id == business_id,
            "client_id": membership.client_id == client_id,
            "role": membership.role == actor.tenant_membership_role,
            "active": membership.is_active,
        }

        print("Validation checks:", checks)

        if not all(checks.values()):
            print("FAILED: Membership identity mismatch")
            raise AuthorizationError()

        print("SUCCESS: Tenant member identity validated")
        print("====================================\n")

    # --------------------------------------
    # AUTHORIZE INDIVIDUAL SCHEDULE ACTION
    # --------------------------------------

    def authorize_schedule_action(
        self,
        actor: ActorContext,
        permission: Permission,
        business_id: str,
        client_id: str,
        target_schedule_id: UUID | None = None,
    ) -> None:

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id,
        )

        allowed_permissions = {
            Permission.TASK_SCHEDULE_CREATE,
            Permission.TASK_SCHEDULE_VIEW,
            Permission.TASK_SCHEDULE_UPDATE,
            Permission.TASK_SCHEDULE_RESCHEDULE,
            Permission.TASK_SCHEDULE_CANCEL,
            Permission.TASK_SCHEDULE_ACTIVATE,
            Permission.TASK_SCHEDULE_DEACTIVATE,
        }

        if permission not in allowed_permissions:
            raise AuthorizationError()

        self.validate_actor_identity(
            actor=actor,
            business_id=business_id,
            client_id=client_id,
        )

        target_required_permissions = {
            Permission.TASK_SCHEDULE_VIEW,
            Permission.TASK_SCHEDULE_UPDATE,
            Permission.TASK_SCHEDULE_RESCHEDULE,
            Permission.TASK_SCHEDULE_CANCEL,
            Permission.TASK_SCHEDULE_ACTIVATE,
            Permission.TASK_SCHEDULE_DEACTIVATE,
        }

        if (
            permission in target_required_permissions
            and target_schedule_id is None
        ):
            raise AuthorizationError()

        # Validate the individual TaskSchedule when a target is supplied.
        if target_schedule_id is not None:

            if not isinstance(target_schedule_id, UUID):
                raise AuthorizationError()

            schedule = self.task_schedule_repository.get_by_id(
                schedule_id=target_schedule_id,
                business_id=business_id,
                client_id=client_id,
            )

            if schedule is None:
                raise AuthorizationError()

        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        return None

    # --------------------------------------
    # AUTHORIZE SCHEDULE COLLECTION
    # --------------------------------------

    def authorize_schedule_collection(
        self,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:

        business_id, client_id = self._validate_tenant_ids(
            business_id,
            client_id,
        )

        self.validate_actor_identity(
            actor=actor,
            business_id=business_id,
            client_id=client_id,
        )

        self.authorization_service.authorize(
            actor=actor,
            permission=Permission.TASK_SCHEDULE_VIEW,
            business_id=business_id,
            client_id=client_id,
        )

        return None
