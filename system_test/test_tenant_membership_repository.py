
from datetime import datetime, timezone, timedelta

import pytest

from agent.tenant_membership import (
    TenantMembership,
    TenantMembershipRole,
)
from agent.tenant_membership_repository import (
    InMemoryTenantMembershipRepository,
)


@pytest.fixture
def repository():
    return InMemoryTenantMembershipRepository()


@pytest.fixture
def membership():
    now = datetime.now(timezone.utc)

    return TenantMembership(
        membership_id="membership_101",
        user_id="user_101",
        business_id="hotel_101",
        client_id="client_101",
        role=TenantMembershipRole.TENANT_ADMIN,
        created_at=now,
        updated_at=now,
    )


def make_membership(
    membership_id="membership_101",
    user_id="user_101",
    business_id="hotel_101",
    client_id="client_101",
    role=TenantMembershipRole.TENANT_ADMIN,
    is_active=True,
):
    now = datetime.now(timezone.utc)

    return TenantMembership(
        membership_id=membership_id,
        user_id=user_id,
        business_id=business_id,
        client_id=client_id,
        role=role,
        is_active=is_active,
        created_at=now,
        updated_at=now,
    )


# --------------------------------------------------
# 1. Add
# --------------------------------------------------

def test_add_membership(repository, membership):
    result = repository.add(membership)

    assert result == membership


def test_add_rejects_invalid_type(repository):
    with pytest.raises(TypeError):
        repository.add({"membership_id": "membership_101"})


def test_add_rejects_duplicate_membership_id(repository, membership):
    repository.add(membership)

    with pytest.raises(ValueError, match="Membership ID"):
        repository.add(membership)


def test_add_rejects_second_active_membership_for_same_tenant(repository):
    first = make_membership()
    second = make_membership(membership_id="membership_102")

    repository.add(first)

    with pytest.raises(ValueError, match="active membership"):
        repository.add(second)


def test_add_allows_same_user_in_different_tenants(repository):
    first = make_membership()
    second = make_membership(
        membership_id="membership_102",
        business_id="hotel_202",
        client_id="client_202",
        role=TenantMembershipRole.MANAGER,
    )

    repository.add(first)
    repository.add(second)

    assert len(repository.list_by_user("user_101")) == 2


def test_add_allows_different_users_in_same_tenant(repository):
    first = make_membership()
    second = make_membership(
        membership_id="membership_102",
        user_id="user_202",
    )

    repository.add(first)
    repository.add(second)

    assert len(repository.list_by_tenant("hotel_101", "client_101")) == 2


def test_add_allows_revoked_historical_membership(repository):
    active = make_membership()
    revoked = make_membership(
        membership_id="membership_102",
        is_active=False,
    )

    repository.add(active)
    repository.add(revoked)

    assert len(repository.list_by_user("user_101")) == 2


# --------------------------------------------------
# 2. Get
# --------------------------------------------------

def test_get_by_id(repository, membership):
    repository.add(membership)

    result = repository.get_by_id(
        "membership_101",
        "hotel_101",
        "client_101",
    )

    assert result == membership


def test_get_by_id_returns_none_for_wrong_tenant(repository, membership):
    repository.add(membership)

    result = repository.get_by_id(
        "membership_101",
        "hotel_202",
        "client_202",
    )

    assert result is None


def test_get_by_id_returns_none_for_missing_membership(repository):
    result = repository.get_by_id(
        "missing",
        "hotel_101",
        "client_101",
    )

    assert result is None


def test_get_active_by_user_and_tenant(repository, membership):
    repository.add(membership)

    result = repository.get_active_by_user_and_tenant(
        "user_101",
        "hotel_101",
        "client_101",
    )

    assert result == membership


def test_get_active_ignores_revoked_membership(repository):
    revoked = make_membership(is_active=False)
    repository.add(revoked)

    result = repository.get_active_by_user_and_tenant(
        "user_101",
        "hotel_101",
        "client_101",
    )

    assert result is None


# --------------------------------------------------
# 3. List
# --------------------------------------------------

def test_list_by_tenant(repository):
    first = make_membership()
    second = make_membership(
        membership_id="membership_102",
        user_id="user_202",
    )
    third = make_membership(
        membership_id="membership_103",
        business_id="hotel_202",
        client_id="client_202",
    )

    repository.add(first)
    repository.add(second)
    repository.add(third)

    result = repository.list_by_tenant("hotel_101", "client_101")

    assert len(result) == 2
    assert first in result
    assert second in result
    assert third not in result


def test_list_by_user_includes_membership_history(repository):
    active = make_membership()
    revoked = make_membership(
        membership_id="membership_102",
        is_active=False,
    )

    repository.add(active)
    repository.add(revoked)

    result = repository.list_by_user("user_101")

    assert len(result) == 2


# --------------------------------------------------
# 4. Exists
# --------------------------------------------------

def test_exists_active_membership(repository, membership):
    repository.add(membership)

    assert repository.exists_active_membership(
        "user_101",
        "hotel_101",
        "client_101",
    ) is True


def test_exists_returns_false_for_revoked_membership(repository):
    repository.add(make_membership(is_active=False))

    assert repository.exists_active_membership(
        "user_101",
        "hotel_101",
        "client_101",
    ) is False


# --------------------------------------------------
# 5. Update
# --------------------------------------------------

def test_update_membership_role(repository, membership):
    repository.add(membership)

    updated = membership.model_copy(
        update={
            "role": TenantMembershipRole.MANAGER,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=1),
        }
    )

    result = repository.update(membership, updated)

    assert result.role == TenantMembershipRole.MANAGER
    assert repository.get_by_id(
        "membership_101",
        "hotel_101",
        "client_101",
    ) == updated


def test_update_can_revoke_membership(repository, membership):
    repository.add(membership)

    revoked = membership.model_copy(
        update={
            "is_active": False,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=1),
        }
    )

    result = repository.update(membership, revoked)

    assert result.is_active is False


def test_update_rejects_reactivation(repository):
    revoked = make_membership(is_active=False)
    repository.add(revoked)

    reactivated = revoked.model_copy(
        update={
            "is_active": True,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=1),
        }
    )

    with pytest.raises(ValueError, match="revoked membership"):
        repository.update(revoked, reactivated)


def test_update_rejects_modifying_revoked_membership(repository):
    revoked = make_membership(is_active=False)
    repository.add(revoked)

    modified = revoked.model_copy(
        update={"role": TenantMembershipRole.MANAGER}
    )

    with pytest.raises(ValueError, match="revoked membership"):
        repository.update(revoked, modified)


@pytest.mark.parametrize(
    "field",
    [
        "membership_id",
        "user_id",
        "business_id",
        "client_id",
        "created_at",
    ],
)
def test_update_rejects_identity_changes(repository, membership, field):
    repository.add(membership)

    changes = {
        "membership_id": "membership_999",
        "user_id": "user_999",
        "business_id": "hotel_999",
        "client_id": "client_999",
        "created_at": membership.created_at + timedelta(days=1),
    }

    updated = membership.model_copy(
        update={field: changes[field]}
    )

    with pytest.raises(ValueError, match="cannot be changed"):
        repository.update(membership, updated)


def test_update_rejects_missing_membership(repository, membership):
    updated = membership.model_copy(
        update={"role": TenantMembershipRole.MANAGER}
    )

    with pytest.raises(ValueError, match="does not exist"):
        repository.update(membership, updated)


def test_update_rejects_stale_membership(repository, membership):
    repository.add(membership)

    updated = membership.model_copy(
        update={
            "role": TenantMembershipRole.MANAGER,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=1),
        }
    )

    repository.update(membership, updated)

    stale_update = membership.model_copy(
        update={
            "role": TenantMembershipRole.MANAGER,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=2),
        }
    )

    with pytest.raises(ValueError, match="stale"):
        repository.update(membership, stale_update)


def test_update_rejects_invalid_types(repository, membership):
    repository.add(membership)

    with pytest.raises(TypeError):
        repository.update(membership, {"is_active": False})


# --------------------------------------------------
# 6. Re-grant after revocation
# --------------------------------------------------

def test_new_membership_can_be_added_after_revocation(repository):
    original = make_membership()
    repository.add(original)

    revoked = original.model_copy(
        update={
            "is_active": False,
            "updated_at": datetime.now(timezone.utc) + timedelta(seconds=1),
        }
    )

    repository.update(original, revoked)

    new_membership = make_membership(
        membership_id="membership_102",
        role=TenantMembershipRole.MANAGER,
    )

    repository.add(new_membership)

    history = repository.list_by_user("user_101")

    assert len(history) == 2
    assert revoked in history
    assert new_membership in history
