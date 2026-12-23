
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.locations import (
    LocationRecord,
    LocationType,
    InMemoryLocationRepository,
    LocationService,
)

from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.activity_log_repository import (
    InMemoryActivityLogRepository,
)
from agent.activity_log_service import ActivityLogService
from agent.actor_context import ActorContext

# ------------------------------------------
# TEST FIXTURES
# ------------------------------------------

@pytest.fixture
def repository():
    return InMemoryLocationRepository()


@pytest.fixture
def activity_log_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_log_repository):
    return ActivityLogService(activity_log_repository)

@pytest.fixture
def service(repository, activity_log_service):
    return LocationService(repository, activity_log_service)


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )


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
# TEST 1: CREATE ROOT LOCATION
# ------------------------------------------

def test_create_root_location(service, repository, actor_context):

    location = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR,
        actor_context=actor_context
    )

    assert isinstance(location, LocationRecord)
    assert location.name == "Ground Floor"
    assert location.parent_location_id is None
    assert location.is_active is True

    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 2: CREATE CHILD LOCATION
# ------------------------------------------

def test_create_child_location(service, repository, actor_context):

    parent = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR,
        actor_context=actor_context
    )

    child = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Lobby",
        location_type=LocationType.PUBLIC_AREA,
        parent_location_id=parent.location_id,
        actor_context=actor_context
    )

    assert child.parent_location_id == parent.location_id
    assert child.name == "Lobby"
    assert len(repository.storage) == 2


# ------------------------------------------
# TEST 3: NONEXISTENT PARENT REJECTED
# ------------------------------------------

def test_create_child_with_nonexistent_parent_rejected(service, actor_context):

    with pytest.raises(
        ValueError,
        match="Parent location does not exist"
    ):
        service.create_location(
            business_id="hotel",
            client_id="gardenia",
            name="Lobby",
            location_type=LocationType.PUBLIC_AREA,
            parent_location_id=uuid4(),
            actor_context=actor_context
        )


# ------------------------------------------
# TEST 4: CROSS-TENANT PARENT REJECTED
# ------------------------------------------

def test_create_child_under_another_tenant_parent_rejected(
    service,
    repository,
    actor_context
):

    parent = service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR,
        actor_context=actor_context
    )

    with pytest.raises(
        ValueError,
        match="Parent location does not exist"
    ):
        service.create_location(
            business_id="hotel",
            client_id="another_client",
            name="Lobby",
            location_type=LocationType.PUBLIC_AREA,
            parent_location_id=parent.location_id,
            actor_context=actor_context
        )

    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 5: INACTIVE PARENT REJECTED
# ------------------------------------------

def test_create_child_under_inactive_parent_rejected(
    service,
    repository,
    actor_context
):

    inactive_parent = create_location_record(
        is_active=False
    )

    repository.add(inactive_parent)

    with pytest.raises(
        ValueError,
        match="inactive location"
    ):
        service.create_location(
            business_id="hotel",
            client_id="gardenia",
            name="Lobby",
            location_type=LocationType.PUBLIC_AREA,
            parent_location_id=inactive_parent.location_id,
            actor_context=actor_context
        )

    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 6: EMPTY LOCATION NAME REJECTED
# ------------------------------------------

def test_create_location_with_empty_name_rejected(service, repository, actor_context):

    with pytest.raises(ValidationError):
        service.create_location(
            business_id="hotel",
            client_id="gardenia",
            name="   ",
            location_type=LocationType.FLOOR,
            actor_context=actor_context
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 7: INVALID LOCATION TYPE REJECTED
# ------------------------------------------

def test_create_location_with_invalid_type_rejected(
    service,
    repository,
    actor_context
):

    with pytest.raises(ValidationError):
        service.create_location(
            business_id="hotel",
            client_id="gardenia",
            name="Ground Floor",
            location_type="hotel_floor",
            actor_context=actor_context
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 8: TENANT IDENTIFIERS REQUIRED
# ------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["business_id", "client_id"]
)
def test_create_location_with_empty_tenant_id_rejected(
    service,
    repository,
    field, actor_context
):

    values = {
        "business_id": "hotel",
        "client_id": "gardenia",
        "name": "Ground Floor",
        "location_type": LocationType.FLOOR
    }

    values[field] = "   "

    with pytest.raises(ValueError):
        service.create_location(**values, actor_context=actor_context)

    assert len(repository.storage) == 0
