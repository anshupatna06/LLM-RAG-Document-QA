import pytest
from unittest.mock import MagicMock

from agent.service_request_authorization_policy import (
    ServiceRequestAuthorizationPolicy,
)
from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.permissions import Permission
from agent.guest_session_service import ValidatedGuestSession
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.authorization_service import AuthorizationError


@pytest.fixture
def dependencies():
    authorization_service = MagicMock()
    staff_service = MagicMock()
    guest_session_service = MagicMock()

    policy = ServiceRequestAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        guest_session_service=guest_session_service,
    )

    return (
        policy,
        authorization_service,
        staff_service,
        guest_session_service,
    )


@pytest.fixture
def guest_actor():
    return ActorContext(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest_123",
        guest_session_id="guest_123",
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def staff_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_123",
        user_id="user_123",
        staff_id="staff_123",
        staff_role=StaffRole.RECEPTIONIST,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def tenant_member_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_123",
        user_id="user_123",
        tenant_membership_id="membership_123",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def service_request():
    request = MagicMock()
    request.request_id = "request_123"
    request.business_id = "business_123"
    request.client_id = "client_123"
    request.room_id = "room_123"
    request.location_id = None
    request.created_by_type = ActivityActorType.GUEST
    request.created_by_id = "guest_123"

    return request


def test_guest_can_create_request_for_associated_room(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    guest_session_service.get_validated_guest_session_by_id.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    result = policy.authorize_request_creation(
        actor=guest_actor,
        room_id="room_123",
    )

    assert result is None

    guest_session_service.get_validated_guest_session_by_id.assert_called_once_with(
        guest_session_id="guest_123",
        business_id="business_123",
        client_id="client_123",
    )




def test_guest_cannot_create_request_for_another_room(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    guest_session_service.get_validated_guest_session_by_id.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=guest_actor,
            room_id="room_410",
        )



def test_guest_cannot_create_request_without_target(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=guest_actor,
        )

    guest_session_service.get_validated_guest_session_by_id.assert_not_called()




def test_guest_cannot_create_request_with_both_targets(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=guest_actor,
            room_id="room_123",
            location_id="location_123",
        )

    guest_session_service.get_validated_guest_session_by_id.assert_not_called()


def test_guest_creation_rejected_for_invalid_session(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    guest_session_service.get_validated_guest_session_by_id.side_effect = (
        ValueError("Invalid or expired guest session.")
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=guest_actor,
            room_id="room_123",
        )



def test_guest_creation_rejected_for_mismatched_tenant(
    dependencies,
    guest_actor,
):
    policy, _, _, guest_session_service = dependencies

    guest_session_service.get_validated_guest_session_by_id.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="another_business",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=guest_actor,
            room_id="room_123",
        )


def test_staff_cannot_use_guest_creation_path(
    dependencies,
    staff_actor,
):
    policy, _, _, guest_session_service = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_request_creation(
            actor=staff_actor,
            room_id="room_123",
        )

    guest_session_service.get_validated_guest_session_by_id.assert_not_called()



def test_guest_can_view_own_request(
    dependencies,
    guest_actor,
    service_request,
):
    policy, authorization_service, _, guest_session_service = dependencies

    guest_session_service.get_validated_guest_session_by_id.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    result = policy.authorize_service_request_action(
        actor=guest_actor,
        permission=Permission.SERVICE_REQUEST_VIEW,
        request=service_request,
    )

    assert result is None
    authorization_service.authorize.assert_not_called()



def test_guest_cannot_view_another_guests_request(
    dependencies,
    guest_actor,
    service_request,
):
    policy, _, _, guest_session_service = dependencies

    service_request.created_by_id = "another_guest"

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=guest_actor,
            permission=Permission.SERVICE_REQUEST_VIEW,
            request=service_request,
        )

    guest_session_service.get_validated_guest_session_by_id.assert_not_called()



def test_guest_cannot_update_service_request(
    dependencies,
    guest_actor,
    service_request,
):
    policy, _, _, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=guest_actor,
            permission=Permission.SERVICE_REQUEST_UPDATE,
            request=service_request,
        )




def test_guest_cannot_view_request_for_another_room(
    dependencies,
    guest_actor,
    service_request,
):
    policy, _, _, guest_session_service = dependencies

    service_request.room_id = "room_410"

    guest_session_service.get_validated_guest_session_by_id.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=guest_actor,
            permission=Permission.SERVICE_REQUEST_VIEW,
            request=service_request,
        )



def test_staff_can_resolve_request_with_permission(
    dependencies,
    staff_actor,
    service_request,
):
    policy, authorization_service, staff_service, _ = dependencies

    staff = MagicMock()
    staff.staff_id = "staff_123"
    staff.user_id = "user_123"
    staff.business_id = "business_123"
    staff.client_id = "client_123"
    staff.role = StaffRole.RECEPTIONIST
    staff.is_active = True

    staff_service.get_staff.return_value = staff

    result = policy.authorize_service_request_action(
        actor=staff_actor,
        permission=Permission.SERVICE_REQUEST_RESOLVE,
        request=service_request,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.SERVICE_REQUEST_RESOLVE,
        business_id="business_123",
        client_id="client_123",
    )



def test_staff_rejected_when_inactive(
    dependencies,
    staff_actor,
    service_request,
):
    policy, _, staff_service, _ = dependencies

    staff = MagicMock()
    staff.staff_id = "staff_123"
    staff.user_id = "user_123"
    staff.business_id = "business_123"
    staff.client_id = "client_123"
    staff.role = StaffRole.RECEPTIONIST
    staff.is_active = False

    staff_service.get_staff.return_value = staff

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=staff_actor,
            permission=Permission.SERVICE_REQUEST_VIEW,
            request=service_request,
        )



def test_staff_cannot_access_another_tenants_request(
    dependencies,
    staff_actor,
    service_request,
):
    policy, authorization_service, staff_service, _ = dependencies

    service_request.business_id = "another_business"

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=staff_actor,
            permission=Permission.SERVICE_REQUEST_VIEW,
            request=service_request,
        )

    authorization_service.authorize.assert_not_called()
    staff_service.get_staff.assert_not_called()



def test_staff_rejected_for_unsupported_permission(
    dependencies,
    staff_actor,
    service_request,
):
    policy, authorization_service, _, _ = dependencies

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=staff_actor,
            permission=Permission.ROOM_CREATE,
            request=service_request,
        )

    authorization_service.authorize.assert_not_called()



def test_tenant_member_can_view_request_with_permission(
    dependencies,
    tenant_member_actor,
    service_request,
):
    policy, authorization_service, staff_service, _ = dependencies

    result = policy.authorize_service_request_action(
        actor=tenant_member_actor,
        permission=Permission.SERVICE_REQUEST_VIEW,
        request=service_request,
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=tenant_member_actor,
        permission=Permission.SERVICE_REQUEST_VIEW,
        business_id="business_123",
        client_id="client_123",
    )

    staff_service.get_staff.assert_not_called()



def test_tenant_member_rejected_without_permission(
    dependencies,
    tenant_member_actor,
    service_request,
):
    policy, authorization_service, _, _ = dependencies

    authorization_service.authorize.side_effect = AuthorizationError()

    with pytest.raises(AuthorizationError):
        policy.authorize_service_request_action(
            actor=tenant_member_actor,
            permission=Permission.SERVICE_REQUEST_RESOLVE,
            request=service_request,
        )