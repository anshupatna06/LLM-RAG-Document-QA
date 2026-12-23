
from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.session_service import AuthenticatedSession
from agent.guest_session_service import (
    GuestSessionService,
    ValidatedGuestSession,
)


class ActorResolutionError(Exception):
    """Raised when an authenticated identity cannot be resolved."""

    def __init__(self):
        super().__init__("Unable to resolve actor identity.")


class ActorResolutionService:
    """
    Resolves authenticated users into trusted actor identities.

    This service does not authenticate users, validate sessions,
    or make authorization decisions.
    """

    def __init__(
        self,
        user_service,
        staff_service,
        membership_service,
        guest_session_service: GuestSessionService,
    ):
        self._user_service = user_service
        self._staff_service = staff_service
        self._membership_service = membership_service
        self._guest_session_service = guest_session_service

    def _get_active_user(
        self,
        authenticated_session: AuthenticatedSession
    ):
        if not isinstance(authenticated_session, AuthenticatedSession):
            raise ActorResolutionError()

        user = self._user_service.get_user_by_id(
            authenticated_session.user_id
        )

        if user is None or not user.is_active:
            raise ActorResolutionError()

        return user

    def resolve_staff_actor(
        self,
        authenticated_session: AuthenticatedSession,
        business_id: str,
        client_id: str,
        staff_id: str,
    ) -> ActorContext:

        user = self._get_active_user(authenticated_session)

        staff = self._staff_service.get_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        # staff = self._staff_service.get_active_staff_by_user(
        #     user_id=user.user_id,
        #     business_id=business_id,
        #     client_id=client_id
        # )

        if staff is None:
            raise ActorResolutionError()

        # Verify that the returned record belongs to the
        # authenticated user and requested tenant.
        if (
            staff.user_id != user.user_id
            or staff.business_id != business_id
            or staff.client_id != client_id
            or not staff.is_active
        ):
            raise ActorResolutionError()

        return ActorContext(
            actor_type=ActivityActorType.STAFF,
            actor_id=staff.staff_id,
            user_id=user.user_id,
            staff_id=staff.staff_id,
            staff_role=staff.role,
            business_id=staff.business_id,
            client_id=staff.client_id,
        )






    def resolve_tenant_member_actor(
        self,
        authenticated_session: AuthenticatedSession,
        business_id: str,
        client_id: str
    ) -> ActorContext:

        user = self._get_active_user(authenticated_session)

        membership = self._membership_service.get_active_membership(
            user_id=user.user_id,
            business_id=business_id,
            client_id=client_id
        )

        if membership is None:
            raise ActorResolutionError()

        if (
            membership.user_id != user.user_id
            or membership.business_id != business_id
            or membership.client_id != client_id
            or not membership.is_active
        ):
            raise ActorResolutionError()

        return ActorContext(
            actor_type=ActivityActorType.TENANT_MEMBER,
            actor_id=membership.membership_id,
            user_id=user.user_id,
            tenant_membership_id=membership.membership_id,
            tenant_membership_role=membership.role,
            business_id=membership.business_id,
            client_id=membership.client_id,
        )




    def resolve_guest_actor(
        self,
        token: str,
    ) -> ActorContext:

        try:
            guest_session = (
                self._guest_session_service.validate_guest_session(token)
            )

        except (TypeError, ValueError):
            raise ActorResolutionError() from None

        if not isinstance(guest_session, ValidatedGuestSession):
            raise ActorResolutionError()

        if (
            not guest_session.guest_session_id
            or not guest_session.business_id
            or not guest_session.client_id
        ):
            raise ActorResolutionError()

        return ActorContext(
            actor_type=ActivityActorType.GUEST,
            actor_id=guest_session.guest_session_id,
            guest_session_id=guest_session.guest_session_id,
            business_id=guest_session.business_id,
            client_id=guest_session.client_id,
        )

