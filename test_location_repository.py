
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.locations import (
    LocationRecord,
    LocationType,
    InMemoryLocationRepository,
)


# ------------------------------------------
# TEST FIXTURE
# ------------------------------------------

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


# ------------------------------------------
# TEST 1: ADD VALID LOCATION
# ------------------------------------------

def test_add_location():

    repository = InMemoryLocationRepository()
    location = create_location()

    result = repository.add(location)

    assert result == location
    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 2: INVALID RECORD TYPE
# ------------------------------------------

def test_add_rejects_invalid_record_type():

    repository = InMemoryLocationRepository()

    with pytest.raises(TypeError):
        repository.add({"name": "Ground Floor"})


# ------------------------------------------
# TEST 3: DUPLICATE LOCATION ID
# ------------------------------------------

def test_duplicate_location_id_rejected():

    repository = InMemoryLocationRepository()

    location = create_location()

    repository.add(location)

    duplicate = create_location(
        location_id=location.location_id,
        name="Reception"
    )

    with pytest.raises(ValueError, match="Duplicate location ID"):
        repository.add(duplicate)


# ------------------------------------------
# TEST 4: RETRIEVE LOCATION BY ID
# ------------------------------------------

def test_get_location_by_id():

    repository = InMemoryLocationRepository()
    location = create_location()

    repository.add(location)

    result = repository.get_by_id(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert result == location


# ------------------------------------------
# TEST 5: CROSS-TENANT RETRIEVAL BLOCKED
# ------------------------------------------

def test_get_by_id_does_not_return_other_tenant_location():

    repository = InMemoryLocationRepository()
    location = create_location()

    repository.add(location)

    result = repository.get_by_id(
        location.location_id,
        "hotel",
        "another_client"
    )

    assert result is None


# ------------------------------------------
# TEST 6: NONEXISTENT LOCATION
# ------------------------------------------

def test_get_nonexistent_location():

    repository = InMemoryLocationRepository()

    result = repository.get_by_id(
        uuid4(),
        "hotel",
        "gardenia"
    )

    assert result is None


# ------------------------------------------
# TEST 7: LIST LOCATIONS BY TENANT
# ------------------------------------------

def test_list_locations_by_tenant():

    repository = InMemoryLocationRepository()

    location_1 = create_location(
        name="Ground Floor"
    )

    location_2 = create_location(
        name="First Floor"
    )

    other_tenant_location = create_location(
        business_id="clinic",
        client_id="another_client",
        name="Reception"
    )

    repository.add(location_1)
    repository.add(location_2)
    repository.add(other_tenant_location)

    result = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert len(result) == 2
    assert location_1 in result
    assert location_2 in result
    assert other_tenant_location not in result


# ------------------------------------------
# TEST 8: UPDATE LOCATION
# ------------------------------------------

def test_update_location():

    repository = InMemoryLocationRepository()

    location = create_location()

    repository.add(location)

    updated_location = LocationRecord(
        **{
            **location.model_dump(),
            "name": "Updated Ground Floor",
            "updated_at": datetime.now(timezone.utc)
        }
    )

    result = repository.update(
        location,
        updated_location
    )

    assert result == updated_location

    stored_location = repository.get_by_id(
        location.location_id,
        location.business_id,
        location.client_id
    )

    assert stored_location.name == "Updated Ground Floor"


# ------------------------------------------
# TEST 9: UPDATE NONEXISTENT LOCATION
# ------------------------------------------

def test_update_nonexistent_location():

    repository = InMemoryLocationRepository()

    location = create_location()

    updated_location = LocationRecord(
        **{
            **location.model_dump(),
            "name": "Updated Location"
        }
    )

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        repository.update(
            location,
            updated_location
        )


# ------------------------------------------
# TEST 10: LOCATION ID CANNOT CHANGE
# ------------------------------------------

def test_update_cannot_change_location_id():

    repository = InMemoryLocationRepository()

    location = create_location()
    repository.add(location)

    updated_location = LocationRecord(
        **{
            **location.model_dump(),
            "location_id": uuid4()
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(
            location,
            updated_location
        )


# ------------------------------------------
# TEST 11: TENANT OWNERSHIP CANNOT CHANGE
# ------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("business_id", "clinic"),
        ("client_id", "another_client")
    ]
)
def test_update_cannot_change_tenant_ownership(field, value):

    repository = InMemoryLocationRepository()

    location = create_location()
    repository.add(location)

    updated_location = LocationRecord(
        **{
            **location.model_dump(),
            field: value
        }
    )

    with pytest.raises(
        ValueError,
        match="identity and tenant ownership"
    ):
        repository.update(
            location,
            updated_location
        )


# ------------------------------------------
# TEST 12: SAME NAME ALLOWED FOR DIFFERENT LOCATIONS
# ------------------------------------------

def test_duplicate_location_names_are_allowed():

    repository = InMemoryLocationRepository()

    location_1 = create_location(
        name="Storage Room"
    )

    location_2 = create_location(
        name="Storage Room"
    )

    repository.add(location_1)
    repository.add(location_2)

    assert len(repository.storage) == 2
