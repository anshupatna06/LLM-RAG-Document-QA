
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
# TEST 1: RETRIEVE EXISTING LOCATION
# ------------------------------------------

def test_get_existing_location(service):

    location = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR
    )

    result = service.get_location(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert result == location
    assert result.location_id == location.location_id
    assert result.name == "Ground Floor"


# ------------------------------------------
# TEST 2: RETRIEVE NONEXISTENT LOCATION
# ------------------------------------------

def test_get_nonexistent_location_rejected(service):

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        service.get_location(
            uuid4(),
            "hotel",
            "gardenia"
        )


# ------------------------------------------
# TEST 3: CROSS-TENANT RETRIEVAL REJECTED
# ------------------------------------------

def test_get_another_tenant_location_rejected(service):

    location = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR
    )

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        service.get_location(
            location.location_id,
            "hotel",
            "another_client"
        )


# ------------------------------------------
# TEST 4: LIST LOCATIONS BY TENANT
# ------------------------------------------

def test_list_locations_by_tenant(service):

    location_1 = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    location_2 = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    location_3 = service.create_location(
        "hotel",
        "gardenia",
        "First Floor",
        LocationType.FLOOR
    )

    result = service.list_locations(
        "hotel",
        "gardenia"
    )

    assert len(result) == 3
    assert location_1 in result
    assert location_2 in result
    assert location_3 in result


# ------------------------------------------
# TEST 5: EMPTY TENANT RETURNS EMPTY LIST
# ------------------------------------------

def test_list_locations_for_empty_tenant(service):

    result = service.list_locations(
        "hotel",
        "gardenia"
    )

    assert result == []
    assert isinstance(result, list)


# ------------------------------------------
# TEST 6: OTHER TENANT LOCATIONS EXCLUDED
# ------------------------------------------

def test_list_locations_excludes_other_tenants(service):

    location_1 = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    location_2 = service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA
    )

    other_tenant_location = service.create_location(
        "hotel",
        "another_client",
        "Reception",
        LocationType.DEPARTMENT_AREA
    )

    result = service.list_locations(
        "hotel",
        "gardenia"
    )

    assert len(result) == 2

    assert location_1 in result
    assert location_2 in result

    assert other_tenant_location not in result

    # Every returned record must belong to the requested tenant.
    assert all(
        location.business_id == "hotel"
        and location.client_id == "gardenia"
        for location in result
    )
