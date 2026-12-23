
import pytest
from uuid import uuid4
from datetime import datetime, timezone

from agent.staff import StaffRecord, StaffRole
from agent.staff_repository import InMemoryStaffRepository


@pytest.fixture
def repository():
    return InMemoryStaffRepository()


@pytest.fixture
def valid_staff_data():
    return {
        "staff_id": "staff_101",
        "user_id": "user_101",
        "business_id": "hotel",
        "client_id": "gardenia",
        "full_name": "Rahul Sharma",
        "department_id": uuid4(),
        "role": StaffRole.RECEPTIONIST,
        "email": "rahul@example.com",
        "phone": "9876543210",
        "is_active": True,
    }


@pytest.fixture
def staff_record(valid_staff_data):
    return StaffRecord(**valid_staff_data)


def create_staff_record(**overrides):
    data = {
        "staff_id": "staff_101",
        "user_id": "user_101",
        "business_id": "hotel",
        "client_id": "gardenia",
        "full_name": "Rahul Sharma",
        "department_id": uuid4(),
        "role": StaffRole.RECEPTIONIST,
        "is_active": True,
    }

    data.update(overrides)

    return StaffRecord(**data)

# --------------------------------------------------
# ADD
# --------------------------------------------------

def test_add_staff_successfully(repository, staff_record):
    result = repository.add(staff_record)

    assert result == staff_record
    assert repository.get_by_id(
        staff_record.staff_id,
        staff_record.business_id,
        staff_record.client_id
    ) == staff_record


def test_add_rejects_duplicate_staff_id(repository, staff_record):
    repository.add(staff_record)

    with pytest.raises(ValueError):
        repository.add(staff_record)


def test_add_rejects_invalid_record(repository):
    with pytest.raises((TypeError, ValueError)):
        repository.add({"staff_id": "staff_101"})


# --------------------------------------------------
# GET BY ID
# --------------------------------------------------

def test_get_by_id_returns_existing_staff(repository, staff_record):
    repository.add(staff_record)

    result = repository.get_by_id(
        staff_record.staff_id,
        staff_record.business_id,
        staff_record.client_id
    )

    assert result == staff_record


def test_get_by_id_returns_none_for_missing_staff(repository):
    result = repository.get_by_id(
        "unknown_staff",
        "hotel",
        "gardenia"
    )

    assert result is None


def test_get_by_id_prevents_cross_tenant_access(repository, staff_record):
    repository.add(staff_record)

    result = repository.get_by_id(
        staff_record.staff_id,
        "hotel",
        "another_client"
    )

    assert result is None


# --------------------------------------------------
# GET BY EMAIL
# --------------------------------------------------

def test_get_by_email_returns_matching_staff(repository, staff_record):
    repository.add(staff_record)

    result = repository.get_by_email(
        staff_record.email,
        staff_record.business_id,
        staff_record.client_id
    )

    assert result == staff_record


def test_get_by_email_returns_none_for_missing_email(repository):
    result = repository.get_by_email(
        "missing@example.com",
        "hotel",
        "gardenia"
    )

    assert result is None


def test_get_by_email_prevents_cross_tenant_access(repository, staff_record):
    repository.add(staff_record)

    result = repository.get_by_email(
        staff_record.email,
        "hotel",
        "another_client"
    )

    assert result is None


def test_same_email_can_exist_across_different_tenants(repository, valid_staff_data):
    first_data = valid_staff_data.copy()

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"

    first_staff = StaffRecord(**first_data)
    second_staff = StaffRecord(**second_data)

    repository.add(first_staff)
    repository.add(second_staff)

    assert repository.get_by_email(
        first_staff.email, "hotel", "gardenia"
    ) == first_staff

    assert repository.get_by_email(
        second_staff.email, "hotel", "taj"
    ) == second_staff


# --------------------------------------------------
# LIST BY TENANT
# --------------------------------------------------

def test_list_by_tenant_returns_only_matching_tenant(repository, valid_staff_data):
    first = StaffRecord(**valid_staff_data)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second = StaffRecord(**second_data)

    third_data = valid_staff_data.copy()
    third_data["staff_id"] = "staff_303"
    third_data["business_id"] = "clinic"
    third = StaffRecord(**third_data)

    repository.add(first)
    repository.add(second)
    repository.add(third)

    result = repository.list_by_tenant("hotel", "gardenia")

    assert result == [first]


def test_list_by_tenant_includes_inactive_staff(repository, valid_staff_data):
    valid_staff_data["is_active"] = False
    inactive_staff = StaffRecord(**valid_staff_data)

    repository.add(inactive_staff)

    result = repository.list_by_tenant("hotel", "gardenia")

    assert inactive_staff in result


def test_list_by_tenant_returns_empty_list_when_no_records(repository):
    result = repository.list_by_tenant("hotel", "gardenia")

    assert result == []


# --------------------------------------------------
# LIST BY DEPARTMENT
# --------------------------------------------------

def test_list_by_department_returns_matching_staff(repository, valid_staff_data):
    department_id = valid_staff_data["department_id"]
    first = StaffRecord(**valid_staff_data)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["user_id"] = "user_202"
    second_data["department_id"] = uuid4()
    
    second = StaffRecord(**second_data)

    repository.add(first)
    repository.add(second)

    result = repository.list_by_department(
        department_id,
        first.business_id,
        first.client_id
    )

    assert result == [first]


def test_list_by_department_prevents_cross_tenant_results(repository, valid_staff_data):
    first = StaffRecord(**valid_staff_data)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second = StaffRecord(**second_data)

    repository.add(first)
    repository.add(second)

    result = repository.list_by_department(
        first.department_id,
        "hotel",
        "gardenia"
    )

    assert result == [first]


def test_list_by_department_includes_inactive_staff(repository, valid_staff_data):
    valid_staff_data["is_active"] = False
    inactive_staff = StaffRecord(**valid_staff_data)

    repository.add(inactive_staff)

    result = repository.list_by_department(
        inactive_staff.department_id,
        "hotel",
        "gardenia"
    )

    assert inactive_staff in result


# --------------------------------------------------
# UPDATE
# --------------------------------------------------

def test_update_staff_mutable_fields(repository, staff_record):
    repository.add(staff_record)

    updated_staff = staff_record.model_copy(
        update={
            "full_name": "Rahul Kumar",
            "phone": "9999999999",
            "updated_at": datetime.now(timezone.utc),
        }
    )

    result = repository.update(staff_record, updated_staff)

    assert result == updated_staff

    stored = repository.get_by_id(
        staff_record.staff_id,
        staff_record.business_id,
        staff_record.client_id
    )

    assert stored.full_name == "Rahul Kumar"
    assert stored.phone == "9999999999"


def test_update_rejects_missing_staff(repository, staff_record):
    updated_staff = staff_record.model_copy(
        update={"full_name": "Updated Name"}
    )

    with pytest.raises(ValueError):
        repository.update(staff_record, updated_staff)


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("staff_id", "staff_999"),
        ("business_id", "clinic"),
        ("client_id", "another_client"),
        ("created_at", datetime(2025, 1, 1, tzinfo=timezone.utc)),
    ],
)
def test_update_rejects_immutable_field_changes(
    repository,
    staff_record,
    field,
    new_value
):
    repository.add(staff_record)

    updated_staff = staff_record.model_copy(
        update={field: new_value}
    )

    with pytest.raises(ValueError):
        repository.update(staff_record, updated_staff)


def test_update_prevents_cross_tenant_update(repository, staff_record):
    repository.add(staff_record)

    updated_staff = staff_record.model_copy(
        update={"full_name": "Updated Name"}
    )

    foreign_staff = staff_record.model_copy(
        update={"client_id": "another_client"}
    )

    with pytest.raises(ValueError):
        repository.update(foreign_staff, updated_staff)



def test_add_rejects_duplicate_active_staff_for_same_user_and_tenant(
    repository,
    staff_record
):
    repository.add(staff_record)

    duplicate = create_staff_record(
        staff_id="staff_102"
    )

    with pytest.raises(ValueError):
        repository.add(duplicate)



def test_add_allows_same_user_in_different_tenant(
    repository,
    staff_record
):
    repository.add(staff_record)

    another_tenant_staff = create_staff_record(
        staff_id="staff_102",
        business_id="hotel_2"
    )

    result = repository.add(another_tenant_staff)

    assert result == another_tenant_staff


def test_add_allows_inactive_historical_staff_for_same_user(
    repository,
    staff_record
):
    repository.add(staff_record)

    historical_staff = create_staff_record(
        staff_id="staff_102",
        is_active=False
    )

    result = repository.add(historical_staff)

    assert result == historical_staff


def test_add_allows_staff_without_user_association(repository):
    staff_1 = create_staff_record(
        staff_id="staff_101",
        user_id=None
    )

    staff_2 = create_staff_record(
        staff_id="staff_102",
        user_id=None
    )

    repository.add(staff_1)
    repository.add(staff_2)

    assert len(
        repository.list_by_tenant("hotel", "gardenia")
    ) == 2


def test_update_rejects_duplicate_active_user_association(repository):
    staff_1 = create_staff_record(
        staff_id="staff_101",
        user_id="user_101"
    )

    staff_2 = create_staff_record(
        staff_id="staff_102",
        user_id="user_102"
    )

    repository.add(staff_1)
    repository.add(staff_2)

    updated_staff = staff_2.model_copy(
        update={"user_id": "user_101"}
    )

    with pytest.raises(ValueError):
        repository.update(staff_2, updated_staff)



def test_update_allows_existing_user_association(repository):
    staff = create_staff_record()

    repository.add(staff)

    updated_staff = staff.model_copy(
        update={"full_name": "Rahul Updated"}
    )

    result = repository.update(staff, updated_staff)

    assert result.user_id == "user_101"
    assert result.full_name == "Rahul Updated"



def test_get_active_by_user_and_tenant_returns_staff(
    repository,
    staff_record
):
    repository.add(staff_record)

    result = repository.get_active_by_user_and_tenant(
        user_id="user_101",
        business_id="hotel",
        client_id="gardenia"
    )

    assert result == staff_record



def test_get_active_by_user_and_tenant_returns_none_for_inactive_staff(
    repository
):
    staff = create_staff_record(is_active=False)

    repository.add(staff)

    result = repository.get_active_by_user_and_tenant(
        user_id="user_101",
        business_id="hotel",
        client_id="gardenia"
    )

    assert result is None



def test_get_active_by_user_and_tenant_returns_none_for_wrong_tenant(
    repository,
    staff_record
):
    repository.add(staff_record)

    result = repository.get_active_by_user_and_tenant(
        user_id="user_101",
        business_id="another_hotel",
        client_id="gardenia"
    )

    assert result is None


def test_add_preserves_historical_staff_when_new_active_record_is_added(
    repository
):
    old_staff = create_staff_record(
        staff_id="staff_101",
        is_active=False
    )

    new_staff = create_staff_record(
        staff_id="staff_102",
        is_active=True
    )

    repository.add(old_staff)
    repository.add(new_staff)

    records = repository.list_by_tenant("hotel", "gardenia")

    assert len(records) == 2
    assert old_staff in records
    assert new_staff in records