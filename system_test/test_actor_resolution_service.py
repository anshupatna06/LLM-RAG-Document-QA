
from unittest.mock import MagicMock

import pytest
from agent.guest_session_service import ValidatedGuestSession

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.actor_resolution_service import (
    ActorResolutionService,
    ActorResolutionError,
)
from agent.session_service import AuthenticatedSession
from agent.staff import StaffRole
from uuid import UUID

@pytest.fixture
def dependencies():
    user_service = MagicMock()
    staff_service = MagicMock()
    membership_service = MagicMock()
    guest_session_service = MagicMock()

    service = ActorResolutionService(
        user_service=user_service,
        staff_service=staff_service,
        membership_service=membership_service,
        guest_session_service = guest_session_service
    )

    return service, user_service, staff_service, membership_service, guest_session_service


@pytest.fixture
def authenticated_session():
    return AuthenticatedSession(
        session_id="session_123",
        user_id="user_123",
    )


@pytest.fixture
def active_user():
    user = MagicMock()
    user.user_id = "user_123"
    user.is_active = True
    return user


@pytest.fixture
def active_staff():
    staff = MagicMock()
    staff.staff_id = "staff_123"
    staff.user_id = "user_123"
    staff.business_id = "business_123"
    staff.client_id = "client_123"
    staff.role = StaffRole.RECEPTIONIST
    staff.is_active = True
    return staff


def test_resolve_staff_actor_success(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
):
    service, user_service, staff_service, _, _ = dependencies

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_staff.return_value = active_staff

    actor = service.resolve_staff_actor(
        authenticated_session=authenticated_session,
        business_id="business_123",
        client_id="client_123",
        staff_id="staff_123",
    )

    assert isinstance(actor, ActorContext)
    assert actor.actor_type == ActivityActorType.STAFF
    assert actor.actor_id == "staff_123"
    assert actor.staff_id == "staff_123"
    assert actor.user_id == "user_123"
    assert actor.staff_role == StaffRole.RECEPTIONIST

    user_service.get_user_by_id.assert_called_once_with("user_123")

    staff_service.get_staff.assert_called_once_with(
        staff_id="staff_123",
        business_id="business_123",
        client_id="client_123",
    )

def test_resolve_staff_actor_when_staff_does_not_exist(
    dependencies,
    authenticated_session,
    active_user,
):
    service, user_service, staff_service, _, _ = dependencies

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_staff.return_value = None

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="unknown_staff",
        )

    staff_service.get_staff.assert_called_once_with(
        staff_id="unknown_staff",
        business_id="business_123",
        client_id="client_123",
    )



def test_resolve_staff_actor_when_user_is_inactive(
    dependencies,
    authenticated_session,
):
    service, user_service, staff_service, _ , _= dependencies

    inactive_user = MagicMock()
    inactive_user.user_id = "user_123"
    inactive_user.is_active = False

    user_service.get_user_by_id.return_value = inactive_user

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )

    staff_service.get_active_staff_by_user.assert_not_called()


def test_resolve_staff_actor_when_user_does_not_exist(
    dependencies,
    authenticated_session,
):
    service, user_service, staff_service, _, _ = dependencies

    user_service.get_user_by_id.return_value = None

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )

    staff_service.get_active_staff_by_user.assert_not_called()


def test_resolve_staff_actor_when_staff_belongs_to_another_user(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
):
    service, user_service, staff_service, _ , _= dependencies

    active_staff.user_id = "another_user"

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_active_staff_by_user.return_value = active_staff

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )


def test_resolve_staff_actor_when_staff_belongs_to_another_tenant(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
):
    service, user_service, staff_service, _ , _= dependencies

    active_staff.business_id = "another_business"

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_active_staff_by_user.return_value = active_staff

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )

from agent.tenant_membership import TenantMembershipRole


@pytest.fixture
def active_membership():
    membership = MagicMock()
    membership.membership_id = "membership_123"
    membership.user_id = "user_123"
    membership.business_id = "business_123"
    membership.client_id = "client_123"
    membership.role = TenantMembershipRole.TENANT_ADMIN
    membership.is_active = True
    return membership



def test_resolve_tenant_member_actor_success(
    dependencies,
    authenticated_session,
    active_user,
    active_membership,
):
    service, user_service, _, membership_service , _= dependencies

    user_service.get_user_by_id.return_value = active_user
    membership_service.get_active_membership.return_value = active_membership

    actor = service.resolve_tenant_member_actor(
        authenticated_session=authenticated_session,
        business_id="business_123",
        client_id="client_123",
    )

    assert isinstance(actor, ActorContext)
    assert actor.actor_type == ActivityActorType.TENANT_MEMBER
    assert actor.actor_id == "membership_123"
    assert actor.user_id == "user_123"
    assert actor.tenant_membership_id == "membership_123"
    assert actor.tenant_membership_role == TenantMembershipRole.TENANT_ADMIN

    user_service.get_user_by_id.assert_called_once_with("user_123")

    membership_service.get_active_membership.assert_called_once_with(
        user_id="user_123",
        business_id="business_123",
        client_id="client_123",
    )



def test_resolve_tenant_member_actor_when_membership_does_not_exist(
    dependencies,
    authenticated_session,
    active_user,
):
    service, user_service, _, membership_service, _ = dependencies

    user_service.get_user_by_id.return_value = active_user
    membership_service.get_active_membership.return_value = None

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )




def test_resolve_tenant_member_actor_when_user_is_inactive(
    dependencies,
    authenticated_session,
):
    service, user_service, _, membership_service, _ = dependencies

    inactive_user = MagicMock()
    inactive_user.user_id = "user_123"
    inactive_user.is_active = False

    user_service.get_user_by_id.return_value = inactive_user

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )

    membership_service.get_active_membership.assert_not_called()





def test_resolve_tenant_member_actor_when_user_does_not_exist(
    dependencies,
    authenticated_session,
):
    service, user_service, _, membership_service, _ = dependencies

    user_service.get_user_by_id.return_value = None

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )

    membership_service.get_active_membership.assert_not_called()





def test_resolve_tenant_member_actor_when_membership_belongs_to_another_user(
    dependencies,
    authenticated_session,
    active_user,
    active_membership,
):
    service, user_service, _, membership_service , _= dependencies

    active_membership.user_id = "another_user"

    user_service.get_user_by_id.return_value = active_user
    membership_service.get_active_membership.return_value = active_membership

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )





def test_resolve_tenant_member_actor_when_membership_belongs_to_another_tenant(
    dependencies,
    authenticated_session,
    active_user,
    active_membership,
):
    service, user_service, _, membership_service , _= dependencies

    active_membership.business_id = "another_business"

    user_service.get_user_by_id.return_value = active_user
    membership_service.get_active_membership.return_value = active_membership

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )




def test_resolve_tenant_member_actor_when_membership_is_inactive(
    dependencies,
    authenticated_session,
    active_user,
    active_membership,
):
    service, user_service, _, membership_service, _ = dependencies

    active_membership.is_active = False

    user_service.get_user_by_id.return_value = active_user
    membership_service.get_active_membership.return_value = active_membership

    with pytest.raises(ActorResolutionError):
        service.resolve_tenant_member_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
        )


def test_resolve_guest_actor_success(dependencies):
    (
        service,
        _,
        _,
        _,
        guest_session_service,
    ) = dependencies

    guest_session_service.validate_guest_session.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    actor = service.resolve_guest_actor("valid_guest_token")

    assert actor.actor_type == ActivityActorType.GUEST
    assert actor.actor_id == "guest_123"
    assert actor.guest_session_id == "guest_123"

    assert actor.business_id == "business_123"
    assert actor.client_id == "client_123"

    assert actor.user_id is None
    assert actor.staff_id is None
    assert actor.tenant_membership_id is None

    guest_session_service.validate_guest_session.assert_called_once_with(
        "valid_guest_token"
    )



def test_resolve_guest_actor_invalid_token(dependencies):
    service, _, _, _, guest_session_service = dependencies

    guest_session_service.validate_guest_session.side_effect = ValueError(
        "Invalid or expired guest session."
    )

    with pytest.raises(ActorResolutionError):
        service.resolve_guest_actor("invalid_token")



def test_resolve_guest_actor_invalid_token_type(dependencies):
    service, _, _, _, guest_session_service = dependencies

    guest_session_service.validate_guest_session.side_effect = TypeError(
        "token must be a string."
    )

    with pytest.raises(ActorResolutionError):
        service.resolve_guest_actor(None)



def test_resolve_guest_actor_rejects_unexpected_session_type(dependencies):
    service, _, _, _, guest_session_service = dependencies

    guest_session_service.validate_guest_session.return_value = MagicMock()

    with pytest.raises(ActorResolutionError):
        service.resolve_guest_actor("valid_guest_token")




def test_resolve_guest_actor_rejects_missing_guest_session_id(dependencies):
    service, _, _, _, guest_session_service = dependencies

    guest_session_service.validate_guest_session.return_value = (
        ValidatedGuestSession(
            guest_session_id="",
            business_id="business_123",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    with pytest.raises(ActorResolutionError):
        service.resolve_guest_actor("valid_guest_token")


def test_resolve_guest_actor_rejects_missing_tenant_scope(dependencies):
    service, _, _, _, guest_session_service = dependencies

    guest_session_service.validate_guest_session.return_value = (
        ValidatedGuestSession(
            guest_session_id="guest_123",
            business_id="",
            client_id="client_123",
            room_id="room_123",
            location_id=None,
        )
    )

    with pytest.raises(ActorResolutionError):
        service.resolve_guest_actor("valid_guest_token")



def test_resolve_staff_actor_when_user_is_inactive(
    dependencies,
    authenticated_session,
):
    service, user_service, staff_service, _, _ = dependencies

    inactive_user = MagicMock()
    inactive_user.user_id = "user_123"
    inactive_user.is_active = False

    user_service.get_user_by_id.return_value = inactive_user

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="staff_123",
        )

    staff_service.get_staff.assert_not_called()




def test_resolve_staff_actor_when_user_does_not_exist(
    dependencies,
    authenticated_session,
):
    service, user_service, staff_service, _, _ = dependencies

    user_service.get_user_by_id.return_value = None

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="staff_123",
        )

    staff_service.get_staff.assert_not_called()



def test_resolve_staff_actor_when_staff_belongs_to_another_user(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
):
    service, user_service, staff_service, _, _ = dependencies

    active_staff.user_id = "another_user"

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="staff_123",
        )



@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("business_id", "another_business"),
        ("client_id", "another_client"),
    ],
)
def test_resolve_staff_actor_when_staff_belongs_to_another_tenant(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
    field,
    invalid_value,
):
    service, user_service, staff_service, _, _ = dependencies

    setattr(active_staff, field, invalid_value)

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="staff_123",
        )




def test_resolve_staff_actor_when_staff_is_inactive(
    dependencies,
    authenticated_session,
    active_user,
    active_staff,
):
    service, user_service, staff_service, _, _ = dependencies

    active_staff.is_active = False

    user_service.get_user_by_id.return_value = active_user
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(ActorResolutionError):
        service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id="staff_123",
        )


def test_resolve_correct_staff_actor_when_user_has_multiple_active_associations(
    dependencies,
    authenticated_session,
    active_user,
):
    service, user_service, staff_service, _, _ = dependencies

    def create_staff(staff_id, role):
        staff = MagicMock()
        staff.staff_id = staff_id
        staff.user_id = "user_123"
        staff.business_id = "business_123"
        staff.client_id = "client_123"
        staff.role = role
        staff.is_active = True
        return staff

    receptionist = create_staff(
        staff_id="staff_receptionist",
        role=StaffRole.RECEPTIONIST,
    )

    supervisor = create_staff(
        staff_id="staff_supervisor",
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
    )

    attendant = create_staff(
        staff_id="staff_attendant",
        role=StaffRole.HOUSEKEEPING_ATTENDANT,
    )

    staff_records = {
        "staff_receptionist": receptionist,
        "staff_supervisor": supervisor,
        "staff_attendant": attendant,
    }

    user_service.get_user_by_id.return_value = active_user

    staff_service.get_staff.side_effect = (
        lambda *, staff_id, business_id, client_id:
        staff_records.get(staff_id)
    )

    selected_associations = [
        ("staff_receptionist", StaffRole.RECEPTIONIST),
        ("staff_supervisor", StaffRole.HOUSEKEEPING_SUPERVISOR),
        ("staff_attendant", StaffRole.HOUSEKEEPING_ATTENDANT),
    ]

    for staff_id, expected_role in selected_associations:
        actor = service.resolve_staff_actor(
            authenticated_session=authenticated_session,
            business_id="business_123",
            client_id="client_123",
            staff_id=staff_id,
        )

        assert actor.actor_type == ActivityActorType.STAFF
        assert actor.actor_id == staff_id
        assert actor.staff_id == staff_id
        assert actor.user_id == "user_123"
        assert actor.staff_role == expected_role

    assert staff_service.get_staff.call_count == 3
    assert user_service.get_user_by_id.call_count == 3