
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agent.tenant_membership import (
    TenantMembership,
    TenantMembershipRole,
)


@pytest.fixture
def valid_membership_data():
    now = datetime.now(timezone.utc)

    return {
        "membership_id": "membership_101",
        "user_id": "user_101",
        "business_id": "hotel_101",
        "client_id": "client_101",
        "role": TenantMembershipRole.TENANT_ADMIN,
        "created_at": now,
        "updated_at": now,
    }


# --------------------------------------------------
# 1. Valid creation
# --------------------------------------------------

def test_create_tenant_admin_membership(valid_membership_data):
    membership = TenantMembership(**valid_membership_data)

    assert membership.membership_id == "membership_101"
    assert membership.user_id == "user_101"
    assert membership.role == TenantMembershipRole.TENANT_ADMIN
    assert membership.is_active is True


def test_create_manager_membership(valid_membership_data):
    valid_membership_data["role"] = TenantMembershipRole.MANAGER

    membership = TenantMembership(**valid_membership_data)

    assert membership.role == TenantMembershipRole.MANAGER


def test_membership_defaults(valid_membership_data):
    del valid_membership_data["created_at"]
    del valid_membership_data["updated_at"]

    membership = TenantMembership(**valid_membership_data)

    assert membership.is_active is True
    assert membership.created_at.tzinfo is not None
    assert membership.updated_at.tzinfo is not None


# --------------------------------------------------
# 2. Identifier validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "membership_id",
        "user_id",
        "business_id",
        "client_id",
    ],
)
def test_identifier_cannot_be_empty(valid_membership_data, field):
    valid_membership_data[field] = "   "

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


@pytest.mark.parametrize(
    "field",
    [
        "membership_id",
        "user_id",
        "business_id",
        "client_id",
    ],
)
def test_identifier_must_be_string(valid_membership_data, field):
    valid_membership_data[field] = 123

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_identifiers_are_stripped(valid_membership_data):
    valid_membership_data["user_id"] = "  user_101  "

    membership = TenantMembership(**valid_membership_data)

    assert membership.user_id == "user_101"


# --------------------------------------------------
# 3. Role validation
# --------------------------------------------------

def test_invalid_role_is_rejected(valid_membership_data):
    valid_membership_data["role"] = "OWNER"

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_role_string_is_accepted(valid_membership_data):
    valid_membership_data["role"] = "manager"

    membership = TenantMembership(**valid_membership_data)

    assert membership.role == TenantMembershipRole.MANAGER


# --------------------------------------------------
# 4. Boolean validation
# --------------------------------------------------

@pytest.mark.parametrize("value", [1, 0, "true", "false"])
def test_is_active_requires_strict_boolean(valid_membership_data, value):
    valid_membership_data["is_active"] = value

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_is_active_accepts_false(valid_membership_data):
    valid_membership_data["is_active"] = False

    membership = TenantMembership(**valid_membership_data)

    assert membership.is_active is False


# --------------------------------------------------
# 5. Timestamp validation
# --------------------------------------------------

def test_naive_created_at_is_rejected(valid_membership_data):
    valid_membership_data["created_at"] = datetime.now()

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_naive_updated_at_is_rejected(valid_membership_data):
    valid_membership_data["updated_at"] = datetime.now()

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_updated_at_cannot_precede_created_at(valid_membership_data):
    now = datetime.now(timezone.utc)

    valid_membership_data["created_at"] = now
    valid_membership_data["updated_at"] = now - timedelta(days=1)

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


def test_updated_at_can_equal_created_at(valid_membership_data):
    now = datetime.now(timezone.utc)

    valid_membership_data["created_at"] = now
    valid_membership_data["updated_at"] = now

    membership = TenantMembership(**valid_membership_data)

    assert membership.updated_at == membership.created_at


# --------------------------------------------------
# 6. Immutability
# --------------------------------------------------

def test_membership_is_immutable(valid_membership_data):
    membership = TenantMembership(**valid_membership_data)

    with pytest.raises(ValidationError):
        membership.role = TenantMembershipRole.MANAGER


def test_membership_rejects_extra_fields(valid_membership_data):
    valid_membership_data["email"] = "user@example.com"

    with pytest.raises(ValidationError):
        TenantMembership(**valid_membership_data)


# --------------------------------------------------
# 7. Independent tenant memberships
# --------------------------------------------------

def test_same_user_can_have_different_tenant_memberships(
    valid_membership_data,
):
    first = TenantMembership(**valid_membership_data)

    second_data = valid_membership_data.copy()
    second_data["membership_id"] = "membership_102"
    second_data["business_id"] = "hotel_202"
    second_data["client_id"] = "client_202"
    second_data["role"] = TenantMembershipRole.MANAGER

    second = TenantMembership(**second_data)

    assert first.user_id == second.user_id
    assert first.business_id != second.business_id
    assert first.role != second.role
