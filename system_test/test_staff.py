
import pytest

from datetime import datetime, timezone
from uuid import uuid4, UUID

from pydantic import ValidationError

from agent.staff import StaffRecord, StaffRole


@pytest.fixture
def valid_staff_data():
    now = datetime.now(timezone.utc)

    return {
        "staff_id": "staff_101",
        "business_id": "hotel",
        "client_id": "gardenia",
        "full_name": "Rahul Sharma",
        "department_id": uuid4(),
        "role": StaffRole.HOUSEKEEPING_SUPERVISOR,
        "email": "rahul@example.com",
        "phone": "+919876543210",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }


# --------------------------------------------------
# 1. Valid record creation
# --------------------------------------------------

def test_create_valid_staff_record(valid_staff_data):
    staff = StaffRecord(**valid_staff_data)

    assert staff.staff_id == "staff_101"
    assert staff.business_id == "hotel"
    assert staff.client_id == "gardenia"
    assert staff.full_name == "Rahul Sharma"
    assert staff.department_id == valid_staff_data["department_id"]
    assert staff.role == StaffRole.HOUSEKEEPING_SUPERVISOR
    assert staff.email == "rahul@example.com"
    assert staff.phone == "+919876543210"
    assert staff.is_active is True


# --------------------------------------------------
# 2. Default values
# --------------------------------------------------

def test_staff_record_default_values(valid_staff_data):
    staff = StaffRecord(
        staff_id=valid_staff_data["staff_id"],
        business_id=valid_staff_data["business_id"],
        client_id=valid_staff_data["client_id"],
        full_name=valid_staff_data["full_name"],
        department_id=valid_staff_data["department_id"],
        role=valid_staff_data["role"],
    )

    assert staff.is_active is True
    assert staff.email is None
    assert staff.phone is None
    assert staff.created_at.tzinfo is not None
    assert staff.updated_at.tzinfo is not None
    assert staff.created_at == staff.updated_at


# --------------------------------------------------
# 3. Required string validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "staff_id",
        "business_id",
        "client_id",
        "full_name",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        "",
        "   ",
    ],
)
def test_staff_record_rejects_empty_required_strings(
    valid_staff_data,
    field,
    invalid_value,
):
    data = {
        **valid_staff_data,
        field: invalid_value,
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


# --------------------------------------------------
# 4. Required field validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "staff_id",
        "business_id",
        "client_id",
        "full_name",
        "department_id",
        "role",
    ],
)
def test_staff_record_rejects_missing_required_fields(
    valid_staff_data,
    field,
):
    data = valid_staff_data.copy()
    data.pop(field)

    with pytest.raises(ValidationError):
        StaffRecord(**data)


# --------------------------------------------------
# 5. String normalization
# --------------------------------------------------

def test_staff_record_strips_required_string_whitespace(
    valid_staff_data,
):
    data = {
        **valid_staff_data,
        "staff_id": "  staff_101  ",
        "business_id": "  hotel  ",
        "client_id": "  gardenia  ",
        "full_name": "  Rahul Sharma  ",
    }

    staff = StaffRecord(**data)

    assert staff.staff_id == "staff_101"
    assert staff.business_id == "hotel"
    assert staff.client_id == "gardenia"
    assert staff.full_name == "Rahul Sharma"


# --------------------------------------------------
# 6. Email normalization
# --------------------------------------------------

def test_staff_record_normalizes_email(valid_staff_data):
    data = {
        **valid_staff_data,
        "email": "  RAHUL@EXAMPLE.COM  ",
    }

    staff = StaffRecord(**data)

    assert staff.email == "rahul@example.com"


def test_staff_record_accepts_missing_email(valid_staff_data):
    data = {
        **valid_staff_data,
        "email": None,
    }

    staff = StaffRecord(**data)

    assert staff.email is None


# --------------------------------------------------
# 7. Phone normalization
# --------------------------------------------------

def test_staff_record_strips_phone_whitespace(valid_staff_data):
    data = {
        **valid_staff_data,
        "phone": "  +919876543210  ",
    }

    staff = StaffRecord(**data)

    assert staff.phone == "+919876543210"


def test_staff_record_accepts_missing_phone(valid_staff_data):
    data = {
        **valid_staff_data,
        "phone": None,
    }

    staff = StaffRecord(**data)

    assert staff.phone is None


# --------------------------------------------------
# 8. UUID validation
# --------------------------------------------------

def test_staff_record_rejects_invalid_department_id(
    valid_staff_data,
):
    data = {
        **valid_staff_data,
        "department_id": "invalid-uuid",
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


# --------------------------------------------------
# 9. Role validation
# --------------------------------------------------

def test_staff_record_rejects_invalid_role(valid_staff_data):
    data = {
        **valid_staff_data,
        "role": "hotel_manager",
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


@pytest.mark.parametrize(
    "role",
    list(StaffRole),
)
def test_staff_record_accepts_all_defined_roles(
    valid_staff_data,
    role,
):
    data = {
        **valid_staff_data,
        "role": role,
    }

    staff = StaffRecord(**data)

    assert staff.role == role


# --------------------------------------------------
# 10. Active status validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_value",
    [
        "yes",
        1,
        None,
    ],
)
def test_staff_record_rejects_invalid_active_status(
    valid_staff_data,
    invalid_value,
):
    data = {
        **valid_staff_data,
        "is_active": invalid_value,
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


# --------------------------------------------------
# 11. Timestamp validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "created_at",
        "updated_at",
    ],
)
def test_staff_record_rejects_naive_timestamps(
    valid_staff_data,
    field,
):
    data = {
        **valid_staff_data,
        field: datetime.now(),
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


def test_staff_record_rejects_updated_at_before_created_at(
    valid_staff_data,
):
    now = datetime.now(timezone.utc)

    data = {
        **valid_staff_data,
        "created_at": now,
        "updated_at": now.replace(year=now.year - 1),
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


# --------------------------------------------------
# 12. Immutability
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,new_value",
    [
        ("staff_id", "staff_202"),
        ("business_id", "clinic"),
        ("client_id", "another_tenant"),
        ("created_at", datetime.now(timezone.utc)),
    ],
)
def test_staff_record_rejects_identity_modification(
    valid_staff_data,
    field,
    new_value,
):
    staff = StaffRecord(**valid_staff_data)

    with pytest.raises(ValidationError):
        setattr(staff, field, new_value)


# --------------------------------------------------
# 13. Extra fields
# --------------------------------------------------

def test_staff_record_rejects_extra_fields(valid_staff_data):
    data = {
        **valid_staff_data,
        "password": "secret123",
    }

    with pytest.raises(ValidationError):
        StaffRecord(**data)


def test_staff_record_normalizes_blank_optional_contacts(
    valid_staff_data,
):
    data = {
        **valid_staff_data,
        "email": "   ",
        "phone": "   ",
    }

    staff = StaffRecord(**data)

    assert staff.email is None
    assert staff.phone is None