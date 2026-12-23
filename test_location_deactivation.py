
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
# TEST 1: DEACTIVATE LOCATION WITHOUT CHILDREN
# ------------------------------------------

def test_deactivate_location_without_children(service, repository):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.deactivate_location(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert updated.is_active is False

    assert len(repository.storage) == 1

    stored = repository.get_by_id(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert stored.is_active is False


# ------------------------------------------
# TEST 2: ACTIVE CHILD PREVENTS DEACTIVATION
# ------------------------------------------

def test_deactivate_location_with_active_child_rejected(service):

    parent = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id
    )

    with pytest.raises(
        ValueError,
        match="active child locations exist"
    ):
        service.deactivate_location(
            parent.location_id,
            "hotel",
            "gardenia"
        )


# ------------------------------------------
# TEST 3: MULTIPLE ACTIVE CHILDREN PREVENT DEACTIVATION
# ------------------------------------------

def test_deactivate_location_with_multiple_active_children_rejected(
    service
):

    parent = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    service.create_location(
        "hotel",
        "gardenia",
        "Lobby",
        LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id
    )

    service.create_location(
        "hotel",
        "gardenia",
        "Restaurant",
        LocationType.FACILITY,
        parent_location_id=parent.location_id
    )

    with pytest.raises(
        ValueError,
        match="active child locations exist"
    ):
        service.deactivate_location(
            parent.location_id,
            "hotel",
            "gardenia"
        )


# ------------------------------------------
# TEST 4: INACTIVE CHILDREN ALLOW DEACTIVATION
# ------------------------------------------

def test_deactivate_parent_after_children_are_inactive(service):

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

    service.deactivate_location(
        child.location_id,
        "hotel",
        "gardenia"
    )

    updated_parent = service.deactivate_location(
        parent.location_id,
        "hotel",
        "gardenia"
    )

    assert updated_parent.is_active is False


# ------------------------------------------
# TEST 5: NONEXISTENT LOCATION REJECTED
# ------------------------------------------

def test_deactivate_nonexistent_location_rejected(service):

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        service.deactivate_location(
            uuid4(),
            "hotel",
            "gardenia"
        )


# ------------------------------------------
# TEST 6: CROSS-TENANT DEACTIVATION REJECTED
# ------------------------------------------

def test_deactivate_another_tenant_location_rejected(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        service.deactivate_location(
            location.location_id,
            "hotel",
            "another_client"
        )


# ------------------------------------------
# TEST 7: ALREADY INACTIVE LOCATION
# ------------------------------------------

def test_deactivate_already_inactive_location(service, repository):

    inactive_location = create_location_record(
        is_active=False
    )

    repository.add(inactive_location)

    updated = service.deactivate_location(
        inactive_location.location_id,
        "hotel",
        "gardenia"
    )

    assert updated == inactive_location

    assert updated.updated_at == inactive_location.updated_at


# ------------------------------------------
# TEST 8: IDENTITY AND TENANT OWNERSHIP PRESERVED
# ------------------------------------------

def test_deactivation_preserves_identity_and_tenant(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.deactivate_location(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert updated.location_id == location.location_id
    assert updated.business_id == location.business_id
    assert updated.client_id == location.client_id


# ------------------------------------------
# TEST 9: UPDATED TIMESTAMP REFRESHED
# ------------------------------------------

def test_deactivation_refreshes_updated_at(service):

    location = service.create_location(
        "hotel",
        "gardenia",
        "Ground Floor",
        LocationType.FLOOR
    )

    updated = service.deactivate_location(
        location.location_id,
        "hotel",
        "gardenia"
    )

    assert updated.updated_at >= location.updated_at
    assert updated.created_at == location.created_at
