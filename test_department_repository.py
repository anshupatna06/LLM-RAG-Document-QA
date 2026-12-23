
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.departments import (
    DepartmentRecord,
    InMemoryDepartmentRepository,
)


def make_department(**overrides):

    now = datetime.now(timezone.utc)

    data = {
        "department_id": uuid4(),
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Housekeeping",
        "code": "HOUSEKEEPING",
        "description": None,
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }

    data.update(overrides)

    return DepartmentRecord(**data)


# ------------------------------------------
# TEST 1: ADD
# ------------------------------------------

def test_add_department():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    result = repository.add(department)

    assert result == department
    assert len(repository.storage) == 1


def test_add_rejects_invalid_record():

    repository = InMemoryDepartmentRepository()

    with pytest.raises(TypeError):
        repository.add("not a department")


def test_add_rejects_duplicate_department_id():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    duplicate = department.model_copy()

    with pytest.raises(
        ValueError,
        match="Duplicate department ID"
    ):
        repository.add(duplicate)


def test_department_code_must_be_unique_within_tenant():

    repository = InMemoryDepartmentRepository()

    department1 = make_department()
    department2 = make_department(
        department_id=uuid4(),
        name="Housekeeping Operations"
    )

    repository.add(department1)

    with pytest.raises(
        ValueError,
        match="Department code already exists"
    ):
        repository.add(department2)


def test_same_code_is_allowed_for_different_tenant():

    repository = InMemoryDepartmentRepository()

    department1 = make_department()

    department2 = make_department(
        department_id=uuid4(),
        client_id="another_client"
    )

    repository.add(department1)
    repository.add(department2)

    assert len(repository.storage) == 2


# ------------------------------------------
# TEST 2: GET BY ID
# ------------------------------------------

def test_get_department_by_id():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    result = repository.get_by_id(
        department.department_id,
        "hotel",
        "gardenia"
    )

    assert result == department


def test_get_department_rejects_wrong_tenant():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    result = repository.get_by_id(
        department.department_id,
        "hotel",
        "another_client"
    )

    assert result is None


def test_get_unknown_department_returns_none():

    repository = InMemoryDepartmentRepository()

    result = repository.get_by_id(
        uuid4(),
        "hotel",
        "gardenia"
    )

    assert result is None


# ------------------------------------------
# TEST 3: GET BY CODE
# ------------------------------------------

def test_get_department_by_code():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    result = repository.get_by_code(
        "HOUSEKEEPING",
        "hotel",
        "gardenia"
    )

    assert result == department


def test_get_by_code_normalizes_input():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    result = repository.get_by_code(
        "  housekeeping  ",
        "hotel",
        "gardenia"
    )

    assert result == department


def test_get_by_code_is_tenant_scoped():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    result = repository.get_by_code(
        "HOUSEKEEPING",
        "hotel",
        "another_client"
    )

    assert result is None


# ------------------------------------------
# TEST 4: LIST BY TENANT
# ------------------------------------------

def test_list_departments_by_tenant():

    repository = InMemoryDepartmentRepository()

    department1 = make_department()

    department2 = make_department(
        department_id=uuid4(),
        name="Front Office",
        code="FRONT_OFFICE"
    )

    department3 = make_department(
        department_id=uuid4(),
        client_id="another_client"
    )

    repository.add(department1)
    repository.add(department2)
    repository.add(department3)

    result = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert len(result) == 2
    assert department1 in result
    assert department2 in result
    assert department3 not in result


def test_list_departments_for_empty_tenant():

    repository = InMemoryDepartmentRepository()

    result = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert result == []


# ------------------------------------------
# TEST 5: UPDATE
# ------------------------------------------

def test_update_department_name():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "name": "Housekeeping Operations"
        }
    )

    result = repository.update(
        department,
        updated_department
    )

    assert result.name == "Housekeeping Operations"
    assert result.code == "HOUSEKEEPING"
    assert len(repository.storage) == 1


def test_update_department_description():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "description": "Manages room cleaning"
        }
    )

    result = repository.update(
        department,
        updated_department
    )

    assert result.description == "Manages room cleaning"


def test_update_department_active_status():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "is_active": False
        }
    )

    result = repository.update(
        department,
        updated_department
    )

    assert result.is_active is False


def test_update_rejects_unknown_department():

    repository = InMemoryDepartmentRepository()

    department = make_department()

    updated_department = department.model_copy(
        update={
            "name": "Updated Housekeeping"
        }
    )

    with pytest.raises(
        ValueError,
        match="does not exist"
    ):
        repository.update(
            department,
            updated_department
        )


def test_update_rejects_identity_change():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "department_id": uuid4()
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(
            department,
            updated_department
        )


def test_update_rejects_tenant_change():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "client_id": "another_client"
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(
            department,
            updated_department
        )


def test_update_rejects_department_code_change():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    updated_department = department.model_copy(
        update={
            "code": "HOUSEKEEPING_NEW"
        }
    )

    with pytest.raises(
        ValueError,
        match="code cannot be changed"
    ):
        repository.update(
            department,
            updated_department
        )


def test_update_rejects_invalid_record_types():

    repository = InMemoryDepartmentRepository()
    department = make_department()

    repository.add(department)

    with pytest.raises(TypeError):
        repository.update(
            department,
            "invalid"
        )


# ------------------------------------------
# TEST 6: STORAGE INJECTION
# ------------------------------------------

def test_repository_accepts_external_storage():

    storage = []

    repository = InMemoryDepartmentRepository(
        storage=storage
    )

    department = make_department()
    repository.add(department)

    assert storage[0] == department
    assert repository.storage is storage
