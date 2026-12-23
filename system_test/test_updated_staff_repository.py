import pytest

from datetime import datetime, timezone
from uuid import uuid4

from agent.staff import StaffRecord, StaffRole

# Import this from the module where your repository class is defined.
from agent.staff_repository import InMemoryStaffRepository


@pytest.fixture
def staff_repository():
    return InMemoryStaffRepository()


def create_staff_record(
    staff_id: str,
    user_id: str,
    *,
    is_active: bool = True,
) -> StaffRecord:
    now = datetime.now(timezone.utc)

    return StaffRecord(
        staff_id=staff_id,
        user_id=user_id,
        business_id="hotel",
        client_id="gardenia",
        full_name=f"Staff {staff_id}",
        department_id=uuid4(),
        role=StaffRole.HOUSEKEEPING_SUPERVISOR,
        is_active=is_active,
        created_at=now,
        updated_at=now,
    )


# --------------------------------------------------
# 1. Multiple active Staff associations for one User
# --------------------------------------------------

def test_add_allows_multiple_active_staff_for_same_user_and_tenant(
    staff_repository,
):
    user_id = "user_101"

    receptionist = create_staff_record(
        staff_id="staff_101",
        user_id=user_id,
    )

    housekeeping_supervisor = create_staff_record(
        staff_id="staff_102",
        user_id=user_id,
    )

    staff_repository.add(receptionist)
    staff_repository.add(housekeeping_supervisor)

    stored_receptionist = staff_repository.get_by_id(
        staff_id="staff_101",
        business_id="hotel",
        client_id="gardenia",
    )

    stored_supervisor = staff_repository.get_by_id(
        staff_id="staff_102",
        business_id="hotel",
        client_id="gardenia",
    )

    assert stored_receptionist is not None
    assert stored_supervisor is not None

    assert stored_receptionist.user_id == user_id
    assert stored_supervisor.user_id == user_id

    assert stored_receptionist.is_active is True
    assert stored_supervisor.is_active is True

    assert {
        staff.staff_id
        for staff in staff_repository.list_by_user(user_id)
    } == {"staff_101", "staff_102"}


# --------------------------------------------------
# 2. Updating a Staff record to active when another
#    active association already exists for the User
# --------------------------------------------------

def test_update_allows_multiple_active_staff_for_same_user_and_tenant(
    staff_repository,
):
    user_id = "user_101"

    inactive_staff = create_staff_record(
        staff_id="staff_101",
        user_id=user_id,
        is_active=False,
    )

    active_staff = create_staff_record(
        staff_id="staff_102",
        user_id=user_id,
        is_active=True,
    )

    staff_repository.add(inactive_staff)
    staff_repository.add(active_staff)

    updated_staff = StaffRecord(
        **{
            **inactive_staff.model_dump(),
            "is_active": True,
            "updated_at": datetime.now(timezone.utc),
        }
    )

    staff_repository.update(
        inactive_staff,
        updated_staff,
    )

    stored_first_staff = staff_repository.get_by_id(
        staff_id="staff_101",
        business_id="hotel",
        client_id="gardenia",
    )

    stored_second_staff = staff_repository.get_by_id(
        staff_id="staff_102",
        business_id="hotel",
        client_id="gardenia",
    )

    assert stored_first_staff is not None
    assert stored_second_staff is not None

    assert stored_first_staff.is_active is True
    assert stored_second_staff.is_active is True

    assert stored_first_staff.user_id == user_id
    assert stored_second_staff.user_id == user_id