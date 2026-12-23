from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.room_authorization_policy import RoomAuthorizationPolicy
from uuid import uuid4


@pytest.fixture
def authorization_service():
    return MagicMock()


@pytest.fixture
def staff_service():
    return MagicMock()


@pytest.fixture
def tenant_membership_service():
    return MagicMock()


@pytest.fixture
def room_repository():
    return MagicMock()


@pytest.fixture
def policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    room_repository,
):
    return RoomAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        room_repository=room_repository,
    )



@pytest.fixture
def staff_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-101",
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )


@pytest.fixture
def tenant_member_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership-101",
        tenant_membership_id="membership-101",
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
    )



@pytest.fixture
def active_staff():
    return SimpleNamespace(
        staff_id="staff-101",
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.FRONT_OFFICE_MANAGER,
        is_active=True,
    )


@pytest.fixture
def active_membership():
    return SimpleNamespace(
        membership_id="membership-101",
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
        role=TenantMembershipRole.TENANT_ADMIN,
        is_active=True,
    )



def test_valid_active_staff_identity(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.validate_actor_identity(
        actor=staff_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    staff_service.get_staff.assert_called_once_with(
        staff_id="staff-101",
        business_id="hotel",
        client_id="gardenia",
    )



def test_missing_staff_rejected(
    policy,
    staff_service,
    staff_actor,
):
    staff_service.get_staff.return_value = None

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )




def test_inactive_staff_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.is_active = False
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )


def test_stale_staff_role_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.role = StaffRole.RECEPTIONIST
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )




def test_mismatched_staff_user_id_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.user_id = "different-user"
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_valid_active_membership_identity(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    result = policy.validate_actor_identity(
        actor=tenant_member_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    tenant_membership_service.get_active_membership.assert_called_once_with(
        user_id="user-201",
        business_id="hotel",
        client_id="gardenia",
    )



def test_missing_membership_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
):
    tenant_membership_service.get_active_membership.return_value = None

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_inactive_membership_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.is_active = False
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_stale_membership_role_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.role = TenantMembershipRole.MANAGER
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_mismatched_membership_id_rejected(
    policy,
    tenant_membership_service,
    tenant_member_actor,
    active_membership,
):
    active_membership.membership_id = "different-membership"
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.validate_actor_identity(
            actor=tenant_member_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_front_office_manager_can_create_room(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.authorize_room_action(
        actor=staff_actor,
        permission=Permission.ROOM_CREATE,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.ROOM_CREATE,
        business_id="hotel",
        client_id="gardenia",
    )




def test_receptionist_cannot_create_room(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    receptionist_actor = staff_actor.model_copy(
        update={"staff_role": StaffRole.RECEPTIONIST}
    )

    active_staff.role = StaffRole.RECEPTIONIST
    staff_service.get_staff.return_value = active_staff

    authorization_service.authorize.side_effect = AuthorizationError()

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=receptionist_actor,
            permission=Permission.ROOM_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )



def test_room_permission_denied(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff
    authorization_service.authorize.side_effect = AuthorizationError()

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=Permission.ROOM_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )



def test_existing_room_in_tenant_allowed(
    policy,
    room_repository,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    room_id = uuid4()

    staff_service.get_staff.return_value = active_staff
    room_repository.get_by_id.return_value = object()

    result = policy.authorize_room_action(
        actor=staff_actor,
        permission=Permission.ROOM_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_room_id=room_id,
    )

    assert result is None

    room_repository.get_by_id.assert_called_once_with(
        room_id=room_id,
        business_id="hotel",
        client_id="gardenia",
    )

    authorization_service.authorize.assert_called_once()



def test_room_from_another_tenant_rejected(
    policy,
    room_repository,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    room_id = uuid4()

    staff_service.get_staff.return_value = active_staff
    room_repository.get_by_id.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=Permission.ROOM_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_room_id=room_id,
        )

    authorization_service.authorize.assert_not_called()



def test_target_room_required_for_individual_view(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=Permission.ROOM_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_room_id=None,
        )



def test_target_room_required_for_individual_view(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=Permission.ROOM_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_room_id=None,
        )


def test_room_collection_authorized(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.authorize_room_collection(
        actor=staff_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    authorization_service.authorize.assert_called_once_with(
        actor=staff_actor,
        permission=Permission.ROOM_VIEW,
        business_id="hotel",
        client_id="gardenia",
    )




def test_room_collection_permission_denied(
    policy,
    authorization_service,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff
    authorization_service.authorize.side_effect = AuthorizationError()

    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor=staff_actor,
            business_id="hotel",
            client_id="gardenia",
        )



def test_invalid_actor_context_rejected(policy):
    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor="invalid-actor",
            business_id="hotel",
            client_id="gardenia",
        )



def test_system_actor_rejected(
    policy,
    authorization_service,
):
    system_actor = ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor=system_actor,
            business_id="hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()



@pytest.mark.parametrize(
    "business_id,client_id",
    [
        ("", "gardenia"),
        ("   ", "gardenia"),
        ("hotel", ""),
        ("hotel", "   "),
        (None, "gardenia"),
        ("hotel", None),
        (123, "gardenia"),
    ],
)
def test_invalid_tenant_ids_rejected(
    policy,
    authorization_service,
    staff_actor,
    business_id,
    client_id,
):
    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor=staff_actor,
            business_id=business_id,
            client_id=client_id,
        )

    authorization_service.authorize.assert_not_called()



def test_actor_tenant_mismatch_rejected(
    policy,
    staff_service,
    authorization_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor=staff_actor,
            business_id="another-hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()



def test_invalid_permission_type_rejected(
    policy,
    staff_service,
    authorization_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission="room.create",
            business_id="hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()



def test_invalid_target_room_id_rejected(
    policy,
    staff_service,
    room_repository,
    authorization_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=Permission.ROOM_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_room_id="invalid-room-id",
        )

    room_repository.get_by_id.assert_not_called()
    authorization_service.authorize.assert_not_called()



@pytest.mark.parametrize(
    "permission",
    [
        Permission.ROOM_UPDATE,
        Permission.ROOM_DEACTIVATE,
    ],
)
def test_target_room_required_for_update_and_deactivate(
    policy,
    staff_service,
    authorization_service,
    staff_actor,
    active_staff,
    permission,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_room_action(
            actor=staff_actor,
            permission=permission,
            business_id="hotel",
            client_id="gardenia",
            target_room_id=None,
        )

    authorization_service.authorize.assert_not_called()




def test_collection_rejects_invalid_actor(
    policy,
    authorization_service,
):
    with pytest.raises(AuthorizationError):
        policy.authorize_room_collection(
            actor=None,
            business_id="hotel",
            client_id="gardenia",
        )

    authorization_service.authorize.assert_not_called()