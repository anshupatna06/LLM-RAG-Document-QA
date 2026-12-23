
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationService
from agent.authorization_service import AuthorizationError
from agent.guest_session_service import (
    GuestSessionService,
    ValidatedGuestSession,
)
from agent.permissions import Permission
from uuid import UUID

class ServiceRequestAuthorizationPolicy:
    """
    Resource-level authorization for Service Requests.

    Staff and Tenant Member permissions are checked through
    AuthorizationService.

    Guest authorization is handled separately through a
    validated Guest Session and its permitted room/location.
    """

    SERVICE_REQUEST_PERMISSIONS = frozenset({
        Permission.SERVICE_REQUEST_VIEW,
        Permission.SERVICE_REQUEST_UPDATE,
        Permission.SERVICE_REQUEST_RESOLVE,
        Permission.SERVICE_REQUEST_CREATE_OPERATIONAL_TASK,
        Permission.SERVICE_REQUEST_SUBMIT_FOR_VERIFICATION,
        Permission.SERVICE_REQUEST_CANCEL,
        Permission.SERVICE_REQUEST_VERIFY,
        Permission.SERVICE_REQUEST_REJECT,
    })

    GUEST_REQUEST_PERMISSIONS = frozenset({
        Permission.SERVICE_REQUEST_VIEW,
        Permission.SERVICE_REQUEST_CANCEL,
    })

    def __init__(
        self,
        authorization_service: AuthorizationService,
        staff_service,
        guest_session_service: GuestSessionService,
    ):
        self.authorization_service = authorization_service
        self.staff_service = staff_service
        self.guest_session_service = guest_session_service

    # def authorize_request_creation(
    #     self,
    #     *,
    #     actor: ActorContext,
    #     room_id: UUID | None = None,
    #     location_id: UUID | None = None,
    # ) -> None:
    #     """
    #     Authorize creation of a guest Service Request.

    #     The tenant and target scope must match the validated
    #     Guest Session. Staff and Tenant Member creation is not
    #     supported until a dedicated permission is introduced.
    #     """

    #     if not isinstance(actor, ActorContext):
    #         raise AuthorizationError()

    #     if actor.actor_type != ActivityActorType.GUEST:
    #         raise AuthorizationError()

    #     self._validate_target(room_id, location_id)

    #     guest_session = self._get_validated_guest_session(actor)

    #     self._validate_guest_target(
    #         guest_session=guest_session,
    #         room_id=room_id,
    #         location_id=location_id,
    #     )

    #     return None


    def authorize_request_creation(
        self,
        *,
        actor: ActorContext,
        room_id: UUID | None = None,
        location_id: UUID | None = None,
    ) -> None:

        print("\n========== GUEST REQUEST AUTHORIZATION ==========")

        if not isinstance(actor, ActorContext):
            print("FAILED: Invalid ActorContext")
            raise AuthorizationError()

        print("Actor type:", actor.actor_type)
        print("Guest session ID:", actor.guest_session_id)
        print("Business ID:", actor.business_id)
        print("Client ID:", actor.client_id)

        if actor.actor_type != ActivityActorType.GUEST:
            print("FAILED: Actor is not a guest")
            raise AuthorizationError()

        print("Requested room ID:", room_id)
        print("Requested location ID:", location_id)

        # CHECK 1: Target validation
        try:
            self._validate_target(room_id, location_id)
            print("CHECK 1 PASSED: Target validation")

        except AuthorizationError:
            print("CHECK 1 FAILED: Target validation")
            raise

        # CHECK 2: Guest session validation
        try:
            guest_session = self._get_validated_guest_session(actor)
            print("CHECK 2 PASSED: Guest session validation")

        except AuthorizationError:
            print("CHECK 2 FAILED: Guest session validation")
            raise

        # Print only relevant session identifiers and scope.
        print("Validated guest session ID:", guest_session.guest_session_id)
        print("Validated session business:", guest_session.business_id)
        print("Validated session client:", guest_session.client_id)
        print("Session room ID:", guest_session.room_id)
        print("Session location ID:", guest_session.location_id)

        # CHECK 3: Guest target validation
        try:
            self._validate_guest_target(
                guest_session=guest_session,
                room_id=room_id,
                location_id=location_id,
            )

            print("CHECK 3 PASSED: Guest target validation")

        except AuthorizationError:
            print("CHECK 3 FAILED: Guest target validation")
            raise

        print("SUCCESS: Guest request creation authorized")
        print("=================================================\n")

        return None

    def authorize_service_request_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        request,
    ) -> None:
        """
        Authorize an operation on an existing Service Request.

        Staff and Tenant Member actors use centralized role
        permissions. Guest actors can only view their own
        requests associated with their validated session.
        """

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        if permission not in self.SERVICE_REQUEST_PERMISSIONS:
            raise AuthorizationError()

        business_id = getattr(request, "business_id", None)
        client_id = getattr(request, "client_id", None)

        self._validate_tenant_identifiers(
            business_id=business_id,
            client_id=client_id,
        )

        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        if actor.actor_type == ActivityActorType.GUEST:
            self._authorize_guest_request_action(
                actor=actor,
                permission=permission,
                request=request,
            )
            return None

        if actor.actor_type not in (
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        ):
            raise AuthorizationError()

        self.authorization_service.authorize(
            actor=actor,
            permission=permission,
            business_id=business_id,
            client_id=client_id,
        )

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

        return None


    def authorize_service_request_listing(
        self,
        *,
        actor: ActorContext,
        business_id: str,
        client_id: str,
    ) -> None:

        if not isinstance(actor, ActorContext):
            raise AuthorizationError()

        self._validate_tenant_identifiers(
            business_id = business_id,
            client_id = client_id
        )

        if (
            actor.business_id != business_id
            or actor.client_id != client_id
        ):
            raise AuthorizationError()

        if actor.actor_type == ActivityActorType.GUEST:
            self._get_validated_guest_session(actor)
            return

        if actor.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        self.authorization_service.authorize(
            actor,
            Permission.SERVICE_REQUEST_VIEW,
            business_id,
            client_id,
        )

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

        return None

    
    def _authorize_guest_request_action(
        self,
        *,
        actor: ActorContext,
        permission: Permission,
        request,
    ) -> None:

        if permission not in self.GUEST_REQUEST_PERMISSIONS:
            raise AuthorizationError()

        if (
            getattr(request, "created_by_type", None)
            != ActivityActorType.GUEST
        ):
            raise AuthorizationError()

        if (
            getattr(request, "created_by_id", None)
            != actor.guest_session_id
        ):
            raise AuthorizationError()

        guest_session = self._get_validated_guest_session(actor)

        self._validate_guest_target(
            guest_session=guest_session,
            room_id=getattr(request, "room_id", None),
            location_id=getattr(request, "location_id", None),
        )

    def _get_validated_guest_session(
        self,
        actor: ActorContext,
    ) -> ValidatedGuestSession:

        try:
            guest_session = (
                self.guest_session_service.get_validated_guest_session_by_id(
                    guest_session_id=actor.guest_session_id,
                    business_id=actor.business_id,
                    client_id=actor.client_id,
                )
            )
        # except (TypeError, ValueError):
        #     raise AuthorizationError() from None
        except (TypeError, ValueError) as exc:
            print(
                "GUEST SESSION LOOKUP FAILED:",
                type(exc).__name__,
                str(exc),
            )
            raise AuthorizationError() from None

        if not isinstance(guest_session, ValidatedGuestSession):
            raise AuthorizationError()

        if (
            guest_session.guest_session_id != actor.guest_session_id
            or guest_session.business_id != actor.business_id
            or guest_session.client_id != actor.client_id
        ):
            raise AuthorizationError()

        return guest_session

    # @staticmethod
    # def _validate_guest_target(
    #     *,
    #     guest_session: ValidatedGuestSession,
    #     room_id: UUID | None = None,
    #     location_id: UUID | None = None,
    # ) -> None:

    #     if room_id is not None:
    #         if (
    #             guest_session.room_id is None
    #             or guest_session.room_id != room_id
    #             or guest_session.location_id is not None
    #         ):
    #             raise AuthorizationError()

    #     elif location_id is not None:
    #         if (
    #             guest_session.location_id is None
    #             or guest_session.location_id != location_id
    #             or guest_session.room_id is not None
    #         ):
    #             raise AuthorizationError()

    #     else:
    #         raise AuthorizationError()

    @staticmethod
    def _validate_guest_target(
        *,
        guest_session: ValidatedGuestSession,
        room_id: UUID | None = None,
        location_id: UUID | None = None,
    ) -> None:

        print("\n========== GUEST TARGET TYPE DEBUG ==========")

        print("Requested room:", repr(room_id))
        print("Requested room type:", type(room_id))

        print("Session room:", repr(guest_session.room_id))
        print("Session room type:", type(guest_session.room_id))

        print("Requested location:", repr(location_id))
        print("Requested location type:", type(location_id))

        print("Session location:", repr(guest_session.location_id))
        print("Session location type:", type(guest_session.location_id))

        if room_id is not None:

            checks = {
                "session room is None": guest_session.room_id is None,
                "room IDs differ": guest_session.room_id != room_id,
                "session location is not None": (
                    guest_session.location_id is not None
                ),
            }

            print("ROOM VALIDATION CONDITIONS:", checks)

            if any(checks.values()):
                print("ROOM TARGET VALIDATION FAILED")
                raise AuthorizationError()

        elif location_id is not None:

            checks = {
                "session location is None": guest_session.location_id is None,
                "location IDs differ": (
                    guest_session.location_id != location_id
                ),
                "session room is not None": (
                    guest_session.room_id is not None
                ),
            }

            print("LOCATION VALIDATION CONDITIONS:", checks)

            if any(checks.values()):
                print("LOCATION TARGET VALIDATION FAILED")
                raise AuthorizationError()

        else:
            print("FAILED: No target provided")
            raise AuthorizationError()

        print("GUEST TARGET VALIDATION PASSED")
        print("============================================\n")



    @staticmethod
    def _validate_target(
        room_id: UUID | None,
        location_id: UUID | None,
    ) -> None:

        if (room_id is None) == (location_id is None):
            raise AuthorizationError()

        target_id = room_id if room_id is not None else location_id

        if not isinstance(target_id, UUID):
            raise AuthorizationError()


    
    @staticmethod
    def _validate_tenant_identifiers(
        *,
        business_id: str,
        client_id: str,
    ) -> None:

        if (
            not isinstance(business_id, str)
            or not business_id.strip()
            or not isinstance(client_id, str)
            or not client_id.strip()
        ):
            raise AuthorizationError()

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
