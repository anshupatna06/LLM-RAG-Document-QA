
import pytest

from agent.locations import (
    LocationType,
    InMemoryLocationRepository,
    LocationService,
)


@pytest.fixture
def service():
    repository = InMemoryLocationRepository()
    return LocationService(repository)


# ------------------------------------------
# TEST 1: EMPTY BUSINESS ID
# ------------------------------------------

def test_empty_business_id_rejected(service):

    with pytest.raises(
        ValueError,
        match="business_id cannot be empty"
    ):
        service.create_location(
            business_id="",
            client_id="gardenia",
            name="Ground Floor",
            location_type=LocationType.FLOOR
        )


# ------------------------------------------
# TEST 2: EMPTY CLIENT ID
# ------------------------------------------

def test_empty_client_id_rejected(service):

    with pytest.raises(
        ValueError,
        match="client_id cannot be empty"
    ):
        service.create_location(
            business_id="hotel",
            client_id="   ",
            name="Ground Floor",
            location_type=LocationType.FLOOR
        )


# ------------------------------------------
# TEST 3: INVALID BUSINESS ID TYPE
# ------------------------------------------

def test_invalid_business_id_type_rejected(service):

    with pytest.raises(
        ValueError,
        match="business_id must be a string"
    ):
        service.create_location(
            business_id=123,
            client_id="gardenia",
            name="Ground Floor",
            location_type=LocationType.FLOOR
        )


# ------------------------------------------
# TEST 4: INVALID CLIENT ID TYPE
# ------------------------------------------

def test_invalid_client_id_type_rejected(service):

    with pytest.raises(
        ValueError,
        match="client_id must be a string"
    ):
        service.create_location(
            business_id="hotel",
            client_id=None,
            name="Ground Floor",
            location_type=LocationType.FLOOR
        )


# ------------------------------------------
# TEST 5: WHITESPACE NORMALIZATION
# ------------------------------------------

def test_tenant_ids_are_normalized(service):

    location = service.create_location(
        business_id=" hotel ",
        client_id=" gardenia ",
        name="Ground Floor",
        location_type=LocationType.FLOOR
    )

    assert location.business_id == "hotel"
    assert location.client_id == "gardenia"


# ------------------------------------------
# TEST 6: NORMALIZED IDS SUPPORT PARENT LOOKUP
# ------------------------------------------

def test_normalized_ids_work_with_parent_validation(service):

    parent = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR
    )

    child = service.create_location(
        business_id=" hotel ",
        client_id=" gardenia ",
        name="Lobby",
        location_type=LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id
    )

    assert child.business_id == "hotel"
    assert child.client_id == "gardenia"
    assert child.parent_location_id == parent.location_id
