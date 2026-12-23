
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent.locations import LocationRecord, LocationType
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission


from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4
from agent.authorization_service import AuthorizationService
from unittest.mock import Mock

import pytest

from agent.locations import LocationService, LocationRecord, LocationType
from agent.actor_context import ActorContext, ActivityActorType
from agent.location_authorization_policy import LocationAuthorizationPolicy


@pytest.fixture
def repository():
    return MagicMock()


@pytest.fixture
def activity_log_service():
    return MagicMock()


@pytest.fixture
def authorization_policy():
    return Mock(spec=LocationAuthorizationPolicy)


@pytest.fixture
def service(repository, activity_log_service, authorization_policy):
    return LocationService(
        repository=repository,
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy,
    )


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )


@pytest.fixture
def inactive_location():
    return create_location(is_active=False)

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
# TEST 1: VALID LOCATION CREATION
# ------------------------------------------

def test_valid_location_creation():

    location = create_location()

    assert isinstance(location, LocationRecord)
    assert location.name == "Ground Floor"
    assert location.location_type == LocationType.FLOOR
    assert location.business_id == "hotel"
    assert location.client_id == "gardenia"
    assert location.is_active is True


# ------------------------------------------
# TEST 2: EMPTY NAME REJECTED
# ------------------------------------------

def test_empty_name_rejected():

    with pytest.raises(ValidationError):
        create_location(name="   ")


# ------------------------------------------
# TEST 3: EMPTY TENANT IDs REJECTED
# ------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["business_id", "client_id"]
)
def test_empty_tenant_ids_rejected(field):

    with pytest.raises(ValidationError):
        create_location(**{field: "   "})


# ------------------------------------------
# TEST 4: INVALID LOCATION TYPE REJECTED
# ------------------------------------------

def test_invalid_location_type_rejected():

    with pytest.raises(ValidationError):
        create_location(location_type="hotel_floor")


# ------------------------------------------
# TEST 5: SELF-PARENT RELATIONSHIP REJECTED
# ------------------------------------------

def test_location_cannot_be_its_own_parent():

    location_id = uuid4()

    with pytest.raises(ValidationError):
        create_location(
            location_id=location_id,
            parent_location_id=location_id
        )


# ------------------------------------------
# TEST 6: NAIVE TIMESTAMPS REJECTED
# ------------------------------------------

@pytest.mark.parametrize(
    "field",
    ["created_at", "updated_at"]
)
def test_naive_timestamps_rejected(field):

    naive_datetime = datetime.now()

    with pytest.raises(ValidationError):
        create_location(**{field: naive_datetime})


# ------------------------------------------
# TEST 7: UPDATED_AT BEFORE CREATED_AT
# ------------------------------------------

def test_updated_at_cannot_be_before_created_at():

    now = datetime.now(timezone.utc)

    with pytest.raises(ValidationError):
        create_location(
            created_at=now,
            updated_at=now - timedelta(minutes=1)
        )


# ------------------------------------------
# TEST 8: FROZEN RECORD
# ------------------------------------------

def test_location_record_is_immutable():

    location = create_location()

    with pytest.raises(ValidationError):
        location.name = "Reception"


def test_room_is_not_a_valid_location_type():

    with pytest.raises(ValidationError):
        create_location(location_type="room")



def test_activate_inactive_location(
    service,
    repository,
    inactive_location,
    actor_context,
):
    repository.get_by_id.return_value = inactive_location
    repository.update.side_effect = lambda old, new: new

    result = service.activate_location(
        location_id=inactive_location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context,
    )

    assert result.is_active is True



def test_activate_already_active_location(
    service,
    repository,
    activity_log_service,
    actor_context
):
    location = create_location(is_active=True)
    repository.get_by_id.return_value = location

    result = service.activate_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context
    )

    assert result == location

    repository.update.assert_not_called()
    activity_log_service.log_activity.assert_not_called()




def test_activate_child_location_with_active_parent(
    service,
    repository,
    inactive_location,
    actor_context
):
    parent = create_location(
        location_id=uuid4(),
        name="Ground Floor",
        parent_location_id=None,
        is_active=True
    )

    child = inactive_location.model_copy(
        update={"parent_location_id": parent.location_id}
    )

    repository.get_by_id.side_effect = [
        child,
        parent
    ]

    repository.update.side_effect = lambda old, new: new

    result = service.activate_location(
        location_id=child.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context
    )

    assert result.is_active is True
    repository.update.assert_called_once()




def test_activate_child_location_with_inactive_parent_rejected(
    service,
    repository,
    inactive_location,
    actor_context
):
    parent = create_location(
        location_id=uuid4(),
        name="Ground Floor",
        is_active=False
    )

    child = inactive_location.model_copy(
        update={"parent_location_id": parent.location_id}
    )

    repository.get_by_id.side_effect = [
        child,
        parent
    ]

    with pytest.raises(
        ValueError,
        match="inactive parent location"
    ):
        service.activate_location(
            location_id=child.location_id,
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context
        )

    repository.update.assert_not_called()



def test_activate_child_location_with_missing_parent_rejected(
    service,
    repository,
    inactive_location,
    actor_context
):
    child = inactive_location.model_copy(
        update={"parent_location_id": uuid4()}
    )

    repository.get_by_id.side_effect = [
        child,
        None
    ]

    with pytest.raises(
        ValueError,
        match="Parent location does not exist"
    ):
        service.activate_location(
            location_id=child.location_id,
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context
        )

    repository.update.assert_not_called()




def test_activate_nonexistent_location_rejected(
    service,
    repository,
    actor_context
):
    repository.get_by_id.return_value = None

    with pytest.raises(
        ValueError,
        match="Location not found"
    ):
        service.activate_location(
            location_id=uuid4(),
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context
        )

    repository.update.assert_not_called()



def test_activate_location_records_activity(
    service,
    repository,
    activity_log_service,
    inactive_location,
    actor_context
):
    repository.get_by_id.return_value = inactive_location
    repository.update.side_effect = lambda old, new: new

    service.activate_location(
        location_id=inactive_location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context
    )

    activity_log_service.log_activity.assert_called_once()

    logged_data = activity_log_service.log_activity.call_args.kwargs

    assert logged_data["action"] == "location_activated"
    assert logged_data["entity_type"] == "location"
    assert logged_data["entity_id"] == str(inactive_location.location_id)
    assert logged_data["changes"] == {
        "is_active": {
            "old": False,
            "new": True
        }
    }


def test_create_location_authorizes_creation(
    service,
    authorization_policy,
    actor_context,
):
    service.create_location(
        business_id="hotel",
        client_id="gardenia",
        name="Ground Floor",
        location_type=LocationType.FLOOR,
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_CREATE,
        business_id="hotel",
        client_id="gardenia",
    )



def test_get_location_authorizes_view(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    location = create_location()

    repository.get_by_id.return_value = location

    result = service.get_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_VIEW,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=location.location_id,
    )

    repository.get_by_id.assert_called_once_with(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result == location


def test_list_locations_authorizes_collection(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    locations = [
        create_location(),
        create_location(name="First Floor"),
    ]

    repository.list_by_tenant.return_value = locations

    result = service.list_locations(
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_collection.assert_called_once_with(
        actor=actor_context,
        business_id="hotel",
        client_id="gardenia",
    )

    assert result == locations


def test_update_location_authorizes_update(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    

    location = create_location()

    repository.get_by_id.return_value = location

    assert isinstance(repository.get_by_id.return_value, LocationRecord)

    assert isinstance(
        service._get_location_record(
            location_id=location.location_id,
            business_id="hotel",
            client_id="gardenia",
        ),
        LocationRecord,
    )

    service.update_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        name="Updated Ground Floor",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_UPDATE,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=location.location_id,
    )




def test_deactivate_location_authorizes_deactivation(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    location = create_location()

    repository.get_by_id.return_value = location

    service.deactivate_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_DEACTIVATE,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=location.location_id,
    )




def test_activate_location_authorizes_activation(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    location = create_location(is_active=False)

    repository.get_by_id.return_value = location

    service.activate_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_ACTIVATE,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=location.location_id,
    )



def test_create_location_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.create_location(
            business_id="hotel",
            client_id="gardenia",
            name="Ground Floor",
            location_type=LocationType.FLOOR,
            actor_context=actor_context,
        )

    repository.add.assert_not_called()



def test_update_location_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.update_location(
            location_id=uuid4(),
            business_id="hotel",
            client_id="gardenia",
            name="Updated Floor",
            actor_context=actor_context,
        )

    repository.update.assert_not_called()



def test_deactivate_location_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.deactivate_location(
            location_id=uuid4(),
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context,
        )

    repository.update.assert_not_called()


def test_activate_location_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.activate_location(
            location_id=uuid4(),
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context,
        )

    repository.update.assert_not_called()


def test_get_location_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.get_location(
            location_id=uuid4(),
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context
        )

    repository.get_by_id.assert_not_called()



def test_list_locations_stops_when_authorization_fails(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    authorization_policy.authorize_location_collection.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        service.list_locations(
            business_id="hotel",
            client_id="gardenia",
            actor_context=actor_context,
        )

    repository.list_by_tenant.assert_not_called()


def test_update_location_does_not_repeat_view_authorization(
    service,
    repository,
    authorization_policy,
    actor_context,
):
    location = create_location()
    repository.get_by_id.return_value = location

    service.update_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="gardenia",
        name="Updated Ground Floor",
        actor_context=actor_context,
    )

    authorization_policy.authorize_location_action.assert_called_once_with(
        actor=actor_context,
        permission=Permission.LOCATION_UPDATE,
        business_id="hotel",
        client_id="gardenia",
        target_location_id=location.location_id,
    )

    authorization_policy.authorize_location_collection.assert_not_called()