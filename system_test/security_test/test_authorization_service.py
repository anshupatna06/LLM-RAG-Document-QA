
import pytest

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.tenant_membership import TenantMembershipRole
from agent.staff import StaffRole
from agent.authorization_service import (
    AuthorizationService,
    AuthorizationError,
)


@pytest.fixture
def service():
    return AuthorizationService()


@pytest.fixture
def receptionist_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_101",
        user_id="user_101",
        staff_id="staff_101",
        staff_role=StaffRole.RECEPTIONIST,
        business_id="business_123",
        client_id="client_123",
    )


@pytest.fixture
def tenant_admin_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_101",
        user_id="user_101",
        tenant_membership_id="membership_101",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id="business_123",
        client_id="client_123",
    )


def test_staff_permission_is_authorized(
    service,
    receptionist_actor,
):
    result = service.authorize(
        actor=receptionist_actor,
        permission=Permission.ROOM_VIEW,
        business_id="business_123",
        client_id="client_123",
    )

    assert result is None


def test_staff_without_permission_is_denied(
    service,
    receptionist_actor,
):
    with pytest.raises(AuthorizationError):
        service.authorize(
            actor=receptionist_actor,
            permission=Permission.ROOM_CREATE,
            business_id="business_123",
            client_id="client_123",
        )


def test_tenant_admin_permission_is_authorized(
    service,
    tenant_admin_actor,
):
    result = service.authorize(
        actor=tenant_admin_actor,
        permission=Permission.TENANT_MEMBERSHIP_GRANT,
        business_id="business_123",
        client_id="client_123",
    )

    assert result is None


def test_business_id_mismatch_is_denied(
    service,
    receptionist_actor,
):
    with pytest.raises(AuthorizationError):
        service.authorize(
            actor=receptionist_actor,
            permission=Permission.ROOM_VIEW,
            business_id="another_business",
            client_id="client_123",
        )


def test_client_id_mismatch_is_denied(
    service,
    receptionist_actor,
):
    with pytest.raises(AuthorizationError):
        service.authorize(
            actor=receptionist_actor,
            permission=Permission.ROOM_VIEW,
            business_id="business_123",
            client_id="another_client",
        )


def test_unsupported_actor_type_is_denied(service):
    guest_actor = ActorContext(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest_session_101",
        guest_session_id="guest_session_101",
    )

    with pytest.raises(AuthorizationError):
        service.authorize(
            actor=guest_actor,
            permission=Permission.ROOM_VIEW,
            business_id="business_123",
            client_id="client_123",
        )


def test_invalid_actor_input_is_denied(service):
    with pytest.raises(AuthorizationError):
        service.authorize(
            actor="staff_101",
            permission=Permission.ROOM_VIEW,
            business_id="business_123",
            client_id="client_123",
        )


def test_invalid_permission_input_is_denied(
    service,
    receptionist_actor,
):
    with pytest.raises(AuthorizationError):
        service.authorize(
            actor=receptionist_actor,
            permission="room.view",
            business_id="business_123",
            client_id="client_123",
        )
