
from datetime import datetime, timezone, timedelta

import pytest
from pydantic import ValidationError

from agent.user import UserRecord
from agent.user_repository import InMemoryUserRepository

from agent.tenant_membership import (
    TenantMembership,
    TenantMembershipRole,
)
from agent.tenant_membership_repository import (
    InMemoryTenantMembershipRepository,
)
from agent.tenant_membership_service import TenantMembershipService
from agent.user_service import UserService

import pytest

from agent.user import UserRecord
from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService

from agent.tenant_membership import (
    TenantMembership,
    TenantMembershipRole,
)
from agent.tenant_membership_repository import (
    InMemoryTenantMembershipRepository,
)
from agent.tenant_membership_service import TenantMembershipService


@pytest.fixture
def user_repository():
    return InMemoryUserRepository()


@pytest.fixture
def user_service(user_repository):
    return UserService(user_repository)


@pytest.fixture
def membership_repository():
    return InMemoryTenantMembershipRepository()


@pytest.fixture
def active_user(user_service):
    return user_service.create_user(
        user_id="user_101",
        email="user101@example.com",
    )


@pytest.fixture
def service(membership_repository, user_service, active_user):
    return TenantMembershipService(
        membership_repository=membership_repository,
        user_service=user_service,
    )

def create_membership(service, **overrides):
    data = {
        "membership_id": "membership_101",
        "user_id": "user_101",
        "business_id": "hotel_101",
        "client_id": "client_101",
        "role": TenantMembershipRole.TENANT_ADMIN,
    }

    data.update(overrides)

    return service.create_membership(**data)


# --------------------------------------------------
# 1. Service initialization
# --------------------------------------------------

def test_service_initialization(user_service, membership_repository):
    user_service, membership_repository = user_service, membership_repository
    

    result = TenantMembershipService(
        membership_repository=membership_repository,
        user_service=user_service,
    )

    assert result.membership_repository is membership_repository
    assert result.user_service is user_service


def test_service_rejects_invalid_membership_repository():
    with pytest.raises(TypeError):
        TenantMembershipService(
            membership_repository={},
            user_repository=InMemoryUserRepository(),
        )


def test_service_rejects_invalid_user_repository():
    with pytest.raises(TypeError):
        TenantMembershipService(
            membership_repository=InMemoryTenantMembershipRepository(),
            user_repository={},
        )


# --------------------------------------------------
# 2. Create membership
# --------------------------------------------------

def test_create_membership(service):
    membership = create_membership(service)

    assert membership.user_id == "user_101"
    assert membership.role == TenantMembershipRole.TENANT_ADMIN
    assert membership.is_active is True


def test_create_manager_membership(service):
    membership = create_membership(
        service,
        role=TenantMembershipRole.MANAGER,
    )

    assert membership.role == TenantMembershipRole.MANAGER


def test_create_membership_rejects_missing_user(service):
    with pytest.raises(ValueError, match="User does not exist"):
        create_membership(
            service,
            user_id="missing_user",
        )


def test_create_membership_rejects_duplicate_active_membership(service):
    create_membership(service)

    with pytest.raises(ValueError, match="active membership"):
        create_membership(
            service,
            membership_id="membership_102",
        )


def test_create_membership_after_revocation(service):
    original = create_membership(service)

    service.revoke_membership(
        original.membership_id,
        "hotel_101",
        "client_101",
    )

    new_membership = create_membership(
        service,
        membership_id="membership_102",
        role=TenantMembershipRole.MANAGER,
    )

    assert new_membership.is_active is True
    assert new_membership.membership_id == "membership_102"

    history = service.list_user_memberships("user_101")

    assert len(history) == 2


# --------------------------------------------------
# 3. Retrieve membership
# --------------------------------------------------

def test_get_membership(service):
    membership = create_membership(service)

    result = service.get_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    assert result == membership


def test_get_membership_returns_none_for_wrong_tenant(service):
    membership = create_membership(service)

    result = service.get_membership(
        membership.membership_id,
        "hotel_202",
        "client_202",
    )

    assert result is None


def test_get_active_membership(service):
    membership = create_membership(service)

    result = service.get_active_membership(
        "user_101",
        "hotel_101",
        "client_101",
    )

    assert result == membership


def test_get_active_membership_returns_none_after_revocation(service):
    membership = create_membership(service)

    service.revoke_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    result = service.get_active_membership(
        "user_101",
        "hotel_101",
        "client_101",
    )

    assert result is None


# --------------------------------------------------
# 4. List memberships
# --------------------------------------------------

def test_list_tenant_memberships(service):

    service.user_service.create_user(
            user_id="user_202",
            email="user202@example.com",
    )
    first = create_membership(service)

    second = create_membership(
        service,
        membership_id="membership_102",
        user_id="user_202",
    )

    result = service.list_tenant_memberships(
        "hotel_101",
        "client_101",
    )

    assert len(result) == 2
    assert first in result
    assert second in result


def test_list_user_memberships(service):
    first = create_membership(service)

    second = create_membership(
        service,
        membership_id="membership_102",
        business_id="hotel_202",
        client_id="client_202",
        role=TenantMembershipRole.MANAGER,
    )

    result = service.list_user_memberships("user_101")

    assert len(result) == 2
    assert first in result
    assert second in result


def test_list_user_memberships_rejects_missing_user(service):
    with pytest.raises(ValueError, match="User does not exist"):
        service.list_user_memberships("missing_user")


# --------------------------------------------------
# 5. Change role
# --------------------------------------------------

def test_change_role(service):
    membership = create_membership(service)

    updated = service.change_role(
        membership.membership_id,
        "hotel_101",
        "client_101",
        TenantMembershipRole.MANAGER,
    )

    assert updated.role == TenantMembershipRole.MANAGER
    assert updated.updated_at >= membership.updated_at


def test_change_role_is_idempotent(service):
    membership = create_membership(service)

    result = service.change_role(
        membership.membership_id,
        "hotel_101",
        "client_101",
        TenantMembershipRole.TENANT_ADMIN,
    )

    assert result == membership
    assert result.updated_at == membership.updated_at


def test_change_role_rejects_invalid_role(service):
    membership = create_membership(service)

    with pytest.raises(ValidationError):
        service.change_role(
            membership.membership_id,
            "hotel_101",
            "client_101",
            "OWNER",
        )


def test_change_role_rejects_missing_membership(service):
    with pytest.raises(ValueError, match="Membership does not exist"):
        service.change_role(
            "missing_membership",
            "hotel_101",
            "client_101",
            TenantMembershipRole.MANAGER,
        )


def test_change_role_rejects_revoked_membership(service):
    membership = create_membership(service)

    service.revoke_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    with pytest.raises(ValueError, match="revoked membership"):
        service.change_role(
            membership.membership_id,
            "hotel_101",
            "client_101",
            TenantMembershipRole.MANAGER,
        )


# --------------------------------------------------
# 6. Revoke membership
# --------------------------------------------------

def test_revoke_membership(service):
    membership = create_membership(service)

    revoked = service.revoke_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    assert revoked.is_active is False
    assert revoked.updated_at >= membership.updated_at


def test_revoke_membership_is_idempotent(service):
    membership = create_membership(service)

    first = service.revoke_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    second = service.revoke_membership(
        membership.membership_id,
        "hotel_101",
        "client_101",
    )

    assert first == second
    assert first.updated_at == second.updated_at


def test_revoke_missing_membership(service):
    with pytest.raises(ValueError, match="Membership does not exist"):
        service.revoke_membership(
            "missing_membership",
            "hotel_101",
            "client_101",
        )


def test_revoke_rejects_wrong_tenant_scope(service):
    membership = create_membership(service)

    with pytest.raises(ValueError, match="Membership does not exist"):
        service.revoke_membership(
            membership.membership_id,
            "hotel_202",
            "client_202",
        )


# --------------------------------------------------
# 7. Membership history
# --------------------------------------------------

def test_revocation_preserves_membership_history(service):
    original = create_membership(service)

    revoked = service.revoke_membership(
        original.membership_id,
        "hotel_101",
        "client_101",
    )

    history = service.list_user_memberships("user_101")

    assert len(history) == 1
    assert history[0] == revoked
    assert history[0].is_active is False
