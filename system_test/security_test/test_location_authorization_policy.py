
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from uuid import uuid4
from datetime import datetime, timezone

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.authorization_service import (
    AuthorizationService,
    AuthorizationError,
)
from agent.locations import LocationRecord, LocationType
from agent.permissions import Permission
from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole
from agent.staff_service import StaffService
from agent.tenant_membership_service import TenantMembershipService
from agent.location_authorization_policy import (
    LocationAuthorizationPolicy,
)

# Import your existing create_location fixture/factory here.


@pytest.fixture
def authorization_service():
    return AuthorizationService()


@pytest.fixture
def staff_service():
    return MagicMock(spec=StaffService)


@pytest.fixture
def tenant_membership_service():
    return MagicMock(spec=TenantMembershipService)


@pytest.fixture
def location_repository():
    return MagicMock()


@pytest.fixture
def policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    location_repository,
):
    return LocationAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        location_repository=location_repository,
    )


@pytest.fixture
def staff_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-101",
        user_id="user-101",
        staff_id="staff-101",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )


@pytest.fixture
def tenant_admin_actor():
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership-101",
        user_id="user-101",
        tenant_membership_id="membership-101",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id="hotel",
        client_id="gardenia",
    )


@pytest.fixture
def active_staff(staff_actor):
    return SimpleNamespace(
        staff_id=staff_actor.staff_id,
        user_id=staff_actor.user_id,
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.FRONT_OFFICE_MANAGER,
        is_active=True,
    )


@pytest.fixture
def active_membership(tenant_admin_actor):
    return SimpleNamespace(
        membership_id=tenant_admin_actor.tenant_membership_id,
        user_id=tenant_admin_actor.user_id,
        business_id="hotel",
        client_id="gardenia",
        role=TenantMembershipRole.TENANT_ADMIN,
        is_active=True,
    )


def create_location(**overrides):

    now = datetime.now(timezone.utc)

    data = {
        "location_id": uuid4(),
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Ground Floor",
        "location_type": LocationType.FLOOR,
        "parent_location_id": None,
        "description": "Main ground floor",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }

    data.update(overrides)

    return LocationRecord(**data)






def test_staff_actor_with_active_identity_is_authorized(
    policy,
    staff_service,
    location_repository,
    staff_actor,
    active_staff,
):
    location = create_location()

    staff_service.get_staff.return_value = active_staff
    location_repository.get_by_id.return_value = location

    result = policy.authorize_location_action(
        actor=staff_actor,
        permission=Permission.LOCATION_UPDATE,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=str(location.location_id),
    )

    assert result is None

    staff_service.get_staff.assert_called_once_with(
        staff_id="staff-101",
        business_id="hotel",
        client_id="gardenia",
    )


def test_inactive_staff_is_denied(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.is_active = False
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=staff_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )


def test_missing_staff_is_denied(
    policy,
    staff_service,
    staff_actor,
):
    staff_service.get_staff.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=staff_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )


def test_stale_staff_role_is_denied(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    active_staff.role = StaffRole.RECEPTIONIST
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=staff_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )




def test_active_tenant_admin_is_authorized(
    policy,
    tenant_membership_service,
    tenant_admin_actor,
    active_membership,
):
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    result = policy.authorize_location_action(
        actor=tenant_admin_actor,
        permission=Permission.LOCATION_CREATE,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None

    tenant_membership_service.get_active_membership.assert_called_once_with(
        user_id="user-101",
        business_id="hotel",
        client_id="gardenia",
    )


def test_revoked_membership_is_denied(
    policy,
    tenant_membership_service,
    tenant_admin_actor,
    active_membership,
):
    active_membership.is_active = False
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=tenant_admin_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )


def test_missing_membership_is_denied(
    policy,
    tenant_membership_service,
    tenant_admin_actor,
):
    tenant_membership_service.get_active_membership.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=tenant_admin_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )


def test_stale_membership_role_is_denied(
    policy,
    tenant_membership_service,
    tenant_admin_actor,
    active_membership,
):
    active_membership.role = TenantMembershipRole.MANAGER
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=tenant_admin_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )


def test_mismatched_membership_id_is_denied(
    policy,
    tenant_membership_service,
    tenant_admin_actor,
    active_membership,
):
    active_membership.membership_id = "different-membership-id"
    tenant_membership_service.get_active_membership.return_value = (
        active_membership
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=tenant_admin_actor,
            permission=Permission.LOCATION_CREATE,
            business_id="hotel",
            client_id="gardenia",
        )







def test_existing_location_in_same_tenant_is_authorized(
    policy,
    staff_service,
    location_repository,
    staff_actor,
    active_staff,
):
    location = create_location()

    staff_service.get_staff.return_value = active_staff
    location_repository.get_by_id.return_value = location

    result = policy.authorize_location_action(
        actor=staff_actor,
        permission=Permission.LOCATION_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=str(location.location_id),
    )

    assert result is None

    location_repository.get_by_id.assert_called_once_with(
        location_id=str(location.location_id),
        business_id="hotel",
        client_id="gardenia",
    )


def test_location_from_another_tenant_is_denied(
    policy,
    staff_service,
    location_repository,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff
    location_repository.get_by_id.return_value = None

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=staff_actor,
            permission=Permission.LOCATION_VIEW,
            business_id="hotel",
            client_id="gardenia",
            target_location_id="foreign-location-id",
        )


def test_missing_target_location_id_is_rejected(
    policy,
    staff_service,
    staff_actor,
    active_staff,
):
    staff_service.get_staff.return_value = active_staff

    with pytest.raises(ValueError):
        policy.authorize_location_action(
            actor=staff_actor,
            permission=Permission.LOCATION_VIEW,
            business_id="hotel",
            client_id="gardenia",
        )




def test_receptionist_can_view_location(
    policy,
    staff_service,
    location_repository,
):
    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-102",
        user_id="user-102",
        staff_id="staff-102",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.RECEPTIONIST,
    )

    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff-102",
        user_id="user-102",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.RECEPTIONIST,
        is_active=True,
    )

    location = create_location()
    location_repository.get_by_id.return_value = location

    assert policy.authorize_location_action(
        actor=actor,
        permission=Permission.LOCATION_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=str(location.location_id),
    ) is None


def test_receptionist_cannot_update_location(
    policy,
    staff_service,
    location_repository,
):
    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-102",
        user_id="user-102",
        staff_id="staff-102",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.RECEPTIONIST,
    )

    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff-102",
        user_id="user-102",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.RECEPTIONIST,
        is_active=True,
    )

    location = create_location()
    location_repository.get_by_id.return_value = location

    with pytest.raises(AuthorizationError):
        policy.authorize_location_action(
            actor=actor,
            permission=Permission.LOCATION_UPDATE,
            business_id="hotel",
            client_id="gardenia",
            target_location_id=str(location.location_id),
        )


def test_department_staff_cannot_view_locations(
    policy,
    staff_service,
):
    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-103",
        user_id="user-103",
        staff_id="staff-103",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.DEPARTMENT_STAFF,
    )

    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff-103",
        user_id="user-103",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.DEPARTMENT_STAFF,
        is_active=True,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_location_collection(
            actor=actor,
            business_id="hotel",
            client_id="gardenia",
        )




def test_front_office_manager_can_list_locations(
    policy,
    staff_service,
    staff_actor,
    active_staff,
    location_repository,
):
    staff_service.get_staff.return_value = active_staff

    result = policy.authorize_location_collection(
        actor=staff_actor,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result is None
    location_repository.get_by_id.assert_not_called()


def test_department_staff_cannot_list_locations(
    policy,
    staff_service,
):
    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-104",
        user_id="user-104",
        staff_id="staff-104",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.DEPARTMENT_STAFF,
    )

    staff_service.get_staff.return_value = SimpleNamespace(
        staff_id="staff-104",
        user_id="user-104",
        business_id="hotel",
        client_id="gardenia",
        role=StaffRole.DEPARTMENT_STAFF,
        is_active=True,
    )

    with pytest.raises(AuthorizationError):
        policy.authorize_location_collection(
            actor=actor,
            business_id="hotel",
            client_id="gardenia",
        )
