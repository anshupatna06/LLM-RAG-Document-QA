
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agent.locations import (
    LocationRecord,
    LocationType,
    InMemoryLocationRepository,
    LocationService,
)


# ------------------------------------------
# TEST FIXTURES
# ------------------------------------------

@pytest.fixture
def repository():
    return InMemoryLocationRepository()


@pytest.fixture
def service(repository):
    return LocationService(repository)


def create_location_record(**overrides):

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
# TEST 1: RENAME LOCATION
# ------------------------------------------

def test_update_location_name(service, repository):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.update_location(
        location.location_id,
        "hotel",
        "gardenia",
        name="Main Floor"
    )

    assert updated.name == "Main Floor"
    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 2: CHANGE LOCATION TYPE
# ------------------------------------------

def test_update_location_type(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.update_location(
        location.location_id,
        "hotel",
        "gardenia",
        location_type=LocationType.PUBLIC_AREA
    )

    assert updated.location_type == LocationType.PUBLIC_AREA


# ------------------------------------------
# TEST 3: MOVE TO ANOTHER VALID PARENT
# ------------------------------------------

def test_move_location_to_another_parent(service):

    first_floor = service.create_location(
        "hotel",
        "gardenia",
        "First Floor",
        LocationType.FLOOR
    )

    second_floor = service.create_location(
        "hotel",
        "gardenia",
        "Second Floor",
        LocationType.FLOOR
    )

    lobby = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=first_floor.location_id
    )

    updated = service.update_location(
        lobby.location_id,
        "hotel",
        "gardenia",
        parent_location_id=second_floor.location_id
    )

    assert updated.parent_location_id == second_floor.location_id


# ------------------------------------------
# TEST 4: REMOVE EXISTING PARENT
# ------------------------------------------

def test_remove_parent_location(service):

    parent = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    child = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id
    )

    updated = service.update_location(
        child.location_id,
        "hotel",
        "gardenia",
        parent_location_id=None
    )

    assert updated.parent_location_id is None


# ------------------------------------------
# TEST 5: NONEXISTENT PARENT REJECTED
# ------------------------------------------

def test_assign_nonexistent_parent_rejected(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    with pytest.raises(
        ValueError,
        match="Parent location does not exist"
    ):
        service.update_location(
            location.location_id,
            "hotel",
            "gardenia",
            parent_location_id=uuid4()
        )


# ------------------------------------------
# TEST 6: CROSS-TENANT PARENT REJECTED
# ------------------------------------------

def test_assign_another_tenant_parent_rejected(service):

    parent = service.create_location(
        "hotel",
        "another_client",
        "Ground Floor",
        LocationType.FLOOR
    )

    child = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    with pytest.raises(
        ValueError,
        match="Parent location does not exist"
    ):
        service.update_location(
            child.location_id,
            "hotel",
            "gardenia",
            parent_location_id=parent.location_id
        )


# ------------------------------------------
# TEST 7: SELF-PARENT REJECTED
# ------------------------------------------

def test_location_cannot_be_its_own_parent(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    with pytest.raises(
        ValueError,
        match="own parent"
    ):
        service.update_location(
            location.location_id,
            "hotel",
            "gardenia",
            parent_location_id=location.location_id
        )


# ------------------------------------------
# TEST 8: INDIRECT CIRCULAR HIERARCHY REJECTED
# ------------------------------------------

def test_indirect_circular_hierarchy_rejected(service):

    location_a = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    location_b = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=location_a.location_id
    )

    location_c = service.create_location(
        "hotel",
        "gardenia",
        "Reception",
        LocationType.DEPARTMENT_AREA,
        parent_location_id=location_b.location_id
    )

    # Attempt: A -> B -> C -> A

    with pytest.raises(
        ValueError,
        match="Circular location hierarchy"
    ):
        service.update_location(
            location_a.location_id,
            "hotel",
            "gardenia",
            parent_location_id=location_c.location_id
        )


# ------------------------------------------
# TEST 9: CREATION TIMESTAMP PRESERVED
# ------------------------------------------

def test_update_preserves_created_at(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    original_created_at = location.created_at

    updated = service.update_location(
        location.location_id,
        "hotel",
        "gardenia",
        name="Main Floor"
    )

    assert updated.created_at == original_created_at


# ------------------------------------------
# TEST 10: UPDATED TIMESTAMP REFRESHED
# ------------------------------------------

def test_update_refreshes_updated_at(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.update_location(
        location.location_id,
        "hotel",
        "gardenia",
        name="Main Floor"
    )

    assert updated.updated_at >= location.updated_at


# ------------------------------------------
# TEST 11: NONEXISTENT LOCATION UPDATE REJECTED
# ------------------------------------------

def test_update_nonexistent_location_rejected(service):

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        service.update_location(
            uuid4(),
            "hotel",
            "gardenia",
            name="Main Floor"
        )


# ------------------------------------------
# TEST 12: INACTIVE PARENT REJECTED
# ------------------------------------------

def test_assign_inactive_parent_rejected(service, repository):

    inactive_parent = create_location_record(
        is_active=False
    )

    repository.add(inactive_parent)

    child = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    with pytest.raises(
        ValueError,
        match="inactive parent"
    ):
        service.update_location(
            child.location_id,
            "hotel",
            "gardenia",
            parent_location_id=inactive_parent.location_id
        )


# ------------------------------------------
# TEST 13: OMITTED PARENT PRESERVES EXISTING PARENT
# ------------------------------------------

def test_omitted_parent_preserves_existing_parent(service):

    parent = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    child = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id
    )

    updated = service.update_location(
        child.location_id,
        "hotel",
        "gardenia",
        name="Main Lobby"
    )

    assert updated.parent_location_id == parent.location_id


# ------------------------------------------
# TEST 14: INVALID UPDATED NAME REJECTED
# ------------------------------------------

def test_update_with_empty_name_rejected(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    with pytest.raises(ValueError):
        service.update_location(
            location.location_id,
            "hotel",
            "gardenia",
            name="   "
        )


# ------------------------------------------
# TEST 15: INVALID UPDATED TYPE REJECTED
# ------------------------------------------

def test_update_with_invalid_location_type_rejected(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    with pytest.raises(ValueError):
        service.update_location(
            location.location_id,
            "hotel",
            "gardenia",
            location_type="invalid_type"
        )
