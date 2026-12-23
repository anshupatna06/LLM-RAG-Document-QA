
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.departments import DepartmentRecord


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
# TEST 1: BASIC RECORD CREATION
# ------------------------------------------

def test_create_valid_department():

    department = make_department()

    assert department.name == "Housekeeping"
    assert department.code == "HOUSEKEEPING"
    assert department.is_active is True


def test_department_description_is_optional():

    department = make_department(description=None)

    assert department.description is None


def test_department_is_active_by_default():

    department = make_department()

    assert department.is_active is True


# ------------------------------------------
# TEST 2: REQUIRED STRINGS
# ------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["business_id", "client_id", "name"]
)
def test_required_strings_cannot_be_empty(field):

    with pytest.raises(ValidationError):
        make_department(**{field: "   "})


def test_required_strings_are_stripped():

    department = make_department(
        name="  Housekeeping  ",
        business_id="  hotel  ",
        client_id="  gardenia  "
    )

    assert department.name == "Housekeeping"
    assert department.business_id == "hotel"
    assert department.client_id == "gardenia"


# ------------------------------------------
# TEST 3: DEPARTMENT CODE
# ------------------------------------------

def test_department_code_is_normalized():

    department = make_department(
        code=" housekeeping "
    )

    assert department.code == "HOUSEKEEPING"


@pytest.mark.parametrize(
    "code",
    [
        "",
        "   ",
        "HOUSE KEEPING",
        "HOUSE-KEEPING",
        "HOUSE@KEEPING",
    ]
)
def test_invalid_department_codes_are_rejected(code):

    with pytest.raises(ValidationError):
        make_department(code=code)


def test_department_code_supports_numbers_and_underscores():

    department = make_department(
        code="F_AND_B_01"
    )

    assert department.code == "F_AND_B_01"


# ------------------------------------------
# TEST 4: DESCRIPTION
# ------------------------------------------

def test_description_is_stripped():

    department = make_department(
        description="  Manages room cleaning  "
    )

    assert department.description == "Manages room cleaning"


def test_empty_description_is_rejected():

    with pytest.raises(
        ValidationError,
        match="Description cannot be empty"
    ):
        make_department(description="   ")


# ------------------------------------------
# TEST 5: DEPARTMENT STATUS
# ------------------------------------------

def test_inactive_department_is_valid():

    department = make_department(
        is_active=False
    )

    assert department.is_active is False


# ------------------------------------------
# TEST 6: TIMESTAMP VALIDATION
# ------------------------------------------

def test_naive_created_at_is_rejected():

    with pytest.raises(
        ValidationError,
        match="timezone-aware"
    ):
        make_department(
            created_at=datetime.now()
        )


def test_updated_at_cannot_precede_created_at():

    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValidationError,
        match="updated_at cannot be earlier"
    ):
        make_department(
            created_at=now,
            updated_at=now - timedelta(minutes=1)
        )


def test_timestamps_are_normalized_to_utc():

    offset = timezone(timedelta(hours=5, minutes=30))

    timestamp = datetime(
        2026, 12, 1, 10, 0,
        tzinfo=offset
    )

    department = make_department(
        created_at=timestamp,
        updated_at=timestamp
    )

    assert department.created_at.utcoffset() == timedelta(0)


# ------------------------------------------
# TEST 7: IMMUTABILITY
# ------------------------------------------

def test_department_record_is_immutable():

    department = make_department()

    with pytest.raises(ValidationError):
        department.name = "Maintenance"


def test_unknown_fields_are_rejected():

    with pytest.raises(ValidationError):
        make_department(
            unexpected_field="not allowed"
        )
