
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.authorization_service import (
    AuthorizationService,
    AuthorizationError,
)
from agent.staff_service import StaffService
from agent.tenant_membership_service import TenantMembershipService
from uuid import UUID


class LocationAuthorizationPolicy:
    """
    Enforces authorization rules for Location resources.

    AuthorizationService:
        Validates actor context, tenant scope and permissions.

    StaffService:
        Revalidates current Staff identity and active status.

    TenantMembershipService:
        Revalidates current Tenant Membership identity,
        role and active status.

    LocationRepository:
        Validates Location existence within the requested tenant.
    """

    LOCATION_PERMISSIONS = frozenset({
        Permission.LOCATION_CREATE,
        Permission.LOCATION_VIEW,
        Permission.LOCATION_UPDATE,
        Permission.LOCATION_ACTIVATE,
        Permission.LOCATION_DEACTIVATE,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_service: StaffService,
        tenant_membership_service: TenantMembershipService,
        location_repository,
    ):
        if not isinstance(
            authorization_service,
            AuthorizationService,
        ):
            raise TypeError(
                "authorization_service must be an AuthorizationService."
            )

        if not isinstance(staff_service, StaffService):
            raise TypeError(
                "staff_service must be a StaffService."
            )

        if not isinstance(
            tenant_membership_service,
            TenantMembershipService,
        ):
            raise TypeError(
                "tenant_membership_service must be a TenantMembershipService."
            )

        self.authorization_service = authorization_service
        self.staff_service = staff_service
        self.tenant_membership_service = tenant_membership_service
        self.location_repository = location_repository

    # ==========================================
    # Internal Actor Identity Validation
    # ==========================================

    def _validate_actor_identity(
        self,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:
        """
        Revalidate the actor against current identity records.

        This prevents stale ActorContext data from being trusted.
        """

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        # --------------------------------------
        # Staff Actor
        # --------------------------------------

        if actor.actor_type == ActivityActorType.STAFF:

            staff = self.staff_service.get_staff(
                staff_id=actor.staff_id,
                business_id=business_id,
                client_id=client_id,
            )

            if (
                staff is None
                or not staff.is_active
                or staff.staff_id != actor.staff_id
                or staff.user_id != actor.user_id
                or staff.business_id != business_id
                or staff.client_id != client_id
                or staff.role != actor.staff_role
            ):
                raise AuthorizationError()

        # --------------------------------------
        # Tenant Member Actor
        # --------------------------------------

        elif actor.actor_type == ActivityActorType.TENANT_MEMBER:

            membership = (
                self.tenant_membership_service.get_active_membership(
                    user_id=actor.user_id,
                    business_id=business_id,
                    client_id=client_id,
                )
            )

            if (
                membership is None
                or not membership.is_active
                or membership.membership_id != actor.tenant_membership_id
                or membership.user_id != actor.user_id
                or membership.business_id != business_id
                or membership.client_id != client_id
                or membership.role != actor.tenant_membership_role
            ):
                raise AuthorizationError()

        else:
            raise AuthorizationError()

    # ==========================================
    # Internal Tenant Validation
    # ==========================================

    def _validate_tenant_identifiers(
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
            raise ValueError(
                "Valid business_id and client_id are required."
            )

        return business_id.strip(), client_id.strip()

    # ==========================================
    # Individual Location Authorization
    # ==========================================

    def authorize_location_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        business_id: str,
        client_id: str,
        target_location_id: UUID | str | None = None,
    ) -> None:
        """
        Authorize an operation on an individual Location.

        LOCATION_CREATE:
            Does not require an existing Location.

        Other Location permissions:
            Require an existing Location belonging to
            the requested tenant.
        """

        if permission not in self.LOCATION_PERMISSIONS:
            raise ValueError(
                "Invalid permission for Location authorization."
            )

        business_id, client_id = self._validate_tenant_identifiers(
            business_id,
            client_id,
        )
        #print("LOCATION AUTHORIZATION: Started")
        # 1. Revalidate current actor identity.
        self._validate_actor_identity(
            actor=actor,
            business_id=business_id,
            client_id=client_id,
        )


        # 3. Delegate permission evaluation.
        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

        #print("LOCATION AUTHORIZATION: Actor identity PASSED")
        # 2. Validate target Location.
        if permission == Permission.LOCATION_CREATE:

            if target_location_id is not None:
                raise ValueError(
                    "Location creation cannot have a target Location."
                )

        else:

            if isinstance(target_location_id, UUID):
                normalized_location_id = target_location_id

            elif isinstance(target_location_id, str):
                try:
                    normalized_location_id = UUID(target_location_id.strip())
                except ValueError:
                    raise ValueError(
                        "A valid target_location_id is required."
                    ) from None

            else:
                raise ValueError(
                    "A valid target_location_id is required."
                )

            existing_location = self.location_repository.get_by_id(
                location_id=normalized_location_id,
                business_id=business_id,
                client_id=client_id,
            )

            # print("LOCATION AUTHORIZATION: Target lookup completed")
            # print("Existing location:", existing_location)


            if existing_location is None:
                #print("LOCATION AUTHORIZATION FAILED: Location not found")
                raise AuthorizationError()

        
        #print("LOCATION AUTHORIZATION: Permission PASSED")

        return None

    # ==========================================
    # Location Collection Authorization
    # ==========================================

    def authorize_location_collection(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:
        """
        Authorize tenant-wide Location listing.
        """

        business_id, client_id = self._validate_tenant_identifiers(
            business_id,
            client_id,
        )

        # 1. Revalidate current actor identity.
        self._validate_actor_identity(
            actor=actor,
            business_id=business_id,
            client_id=client_id,
        )

        # 2. Delegate collection permission evaluation.
        self.authorization_service.authorize(
            actor=actor,
            permission=Permission.LOCATION_VIEW,
            business_id=business_id,
            client_id=client_id,
        )

        return None
