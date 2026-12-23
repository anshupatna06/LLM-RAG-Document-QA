
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.role_permissions import get_permissions_for_role


class AuthorizationError(Exception):
    """Raised when an actor is not authorized to perform an operation."""

    def __init__(self):
        super().__init__("You are not authorized to perform this operation.")


class AuthorizationService:
    """
    Evaluates whether an actor can perform a requested operation.

    This service does not authenticate users, resolve actor identities,
    or execute business operations.
    """

    def authorize(
        self,
        actor: ActorContext,
        permission: Permission,
        business_id: str,
        client_id: str,
    ) -> None:
        """
        Authorize an actor for a permission within a tenant.

        Raises:
            AuthorizationError: If the actor, permission, tenant scope,
            or role-permission combination is invalid.
        """

        # 1. Validate actor context.
        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # 2. Validate permission.
        if not isinstance(permission, Permission):
            raise AuthorizationError()

        # 3. Validate requested tenant identifiers.
        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

        # 4. Support only explicitly configured actor types.
        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # 5. Verify tenant scope.
        if (
            actor.business_id != business_id.strip()
            or actor.client_id != client_id.strip()
        ):
            raise AuthorizationError()

        # 6. Resolve the actor's role.
        if actor.actor_type == ActivityActorType.STAFF:
            role = actor.staff_role

        else:
            role = actor.tenant_membership_role

        if role is None:
            raise AuthorizationError()

        # 7. Resolve permissions through the central registry.
        allowed_permissions = get_permissions_for_role(role)

        print("\n========== TASK AUTHORIZATION DEBUG ==========")

        print("Actor type:", actor.actor_type)
        print("Actor ID:", actor.actor_id)
        print("Business ID:", actor.business_id)
        print("Client ID:", actor.client_id)

        print("Tenant membership role:", actor.tenant_membership_role)
        print("Staff role:", actor.staff_role)

        print("Resolved role:", role)
        print("Requested permission:", permission)

        print(
            "Permission granted:",
            permission in allowed_permissions,
        )

        print("==============================================\n")


        # print("\n========== AUTHORIZATION DEBUG ==========")
        # print("Actor type:", actor.actor_type)
        # print("Actor ID:", actor.actor_id)
        # print("Role:", role)
        # print("Role type:", type(role))
        # print("Requested permission:", permission)
        # print("Requested permission value:", permission.value)
        # print("Allowed permissions:", allowed_permissions)
        # print(
        #     "ROOM_CREATE included:",
        #     Permission.ROOM_CREATE in allowed_permissions
        # )
        # print("=========================================\n")

        if permission not in allowed_permissions:
            raise AuthorizationError()

        # 8. Deny by default.
        if permission not in allowed_permissions:
            raise AuthorizationError()

        # Authorization succeeded.
        return None
