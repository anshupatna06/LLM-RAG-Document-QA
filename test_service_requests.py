import pytest
from datetime import datetime, timedelta, timezone
from pydantic import ValidationError
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.locations import InMemoryLocationRepository, LocationService, LocationType
from agent.rooms import (
    RoomCreate,
    RoomService,
    InMemoryRoomRepository,
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
)
from agent.actor_context import ActorContext
from agent.service_requests import (
    ServiceRequestService,
    InMemoryServiceRequestRecordRepository,
    ServiceRequestStatus,
    ServiceRequestRecord,
    RequestActorType,
    RequestPriority,
    PrioritySource,
    DEVELOPMENT_ACTOR_ID
)


@pytest.fixture
def services():

    # Fresh storage for every test
    rooms = []
    requests = []
    locations = []

    # Initialize repositories
    room_repository = InMemoryRoomRepository(rooms)
    request_repository = InMemoryServiceRequestRecordRepository(requests)
    location_repository = InMemoryLocationRepository(locations)

    # Activity logging
    activity_log_repository = InMemoryActivityLogRepository()
    activity_log_service = ActivityLogService(activity_log_repository)

    # Initialize services
    room_service = RoomService(room_repository)
    location_service = LocationService(location_repository, activity_log_service)

    # Create a room
    room = room_service.create_room(
        data=RoomCreate(
            room_number="305",
            occupancy_status=OccupancyStatus.OCCUPIED,
            housekeeping_status=HousekeepingStatus.READY,
            availability_status=RoomAvailabilityStatus.AVAILABLE
        ),
        business_id="hotel",
        client_id="taj",
        actor_context=ActorContext
    )

    # Create a location
    location = location_service.create_location(
        business_id="hotel",
        client_id="taj",
        name="Lobby",
        location_type=LocationType.PUBLIC_AREA
    )
    

    

    # Actor context
    actor_context = ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )

    # Initialize ServiceRequestService
    service_request_service = ServiceRequestService(
        room_service,
        location_service,
        request_repository,
        activity_log_service,
        # We will add location_service to this constructor.
    )

    return {
        "room_service": room_service,
        "location_service": location_service,
        "request_service": service_request_service,
        "room_repository": room_repository,
        "request_repository": request_repository,
        "location_repository": location_repository,
        "room": room,
        "location": location,
        "activity_log_repository": activity_log_repository,
        "activity_log_service": activity_log_service,
        "actor_context": actor_context,
    }




def test_create_domain_request(services):

    request_service = services["request_service"]
    room = services["room"]
    actor_context = services["actor_context"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces",
        display_text="2 extra towels",
        actor_context=actor_context,
    )

    # 1. Verify domain object
    assert isinstance(request, ServiceRequestRecord)

    # 2. Verify generated identity
    assert request.request_id is not None

    # 3. Verify correct Room relationship
    assert request.room_id == room.room_id

    # 4. Verify tenant ownership
    assert request.business_id == "hotel"
    assert request.client_id == "taj"

    # 5. Verify initial lifecycle state
    assert request.status == ServiceRequestStatus.PENDING

    # 6. Verify request details
    assert request.request_type == "extra_towels"
    assert request.quantity == 2
    assert request.unit == "pieces"
    assert request.display_text == "2 extra towels"

    # 7. Verify persistence
    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 1
    assert stored_requests[0].request_id == request.request_id


def test_service_request_tenant_isolation(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    # Create a request for Taj
    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces",
        display_text="2 extra towels"
    )

    # Correct tenant should retrieve the request
    taj_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert taj_request is not None

    # Different client should not retrieve it
    other_client_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "marriott"
    )

    assert other_client_request is None

    # Different business should not retrieve it
    other_business_request = request_repository.get_by_id(
        request.request_id,
        "clinic",
        "taj"
    )

    assert other_business_request is None

    # Listing should also respect tenant boundaries
    taj_requests = request_repository.list_by_tenant(
        "hotel",
        "taj"
    )

    marriott_requests = request_repository.list_by_tenant(
        "hotel",
        "marriott"
    )

    assert len(taj_requests) == 1
    assert len(marriott_requests) == 0



def test_create_request_with_nonexistent_room(services):

    request_service = services["request_service"]

    with pytest.raises(ValueError, match="does not exist"):
        request_service.create_domain_request(
            room_number="999",
            request_type="extra_towels",
            business_id="hotel",
            client_id="taj"
        )

    # No invalid request should be persisted
    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 0



def test_create_request_using_another_tenants_room(services):

    request_service = services["request_service"]

    # Fixture created room 305 for hotel/taj.
    # Attempt to access it using hotel/marriott.

    with pytest.raises(ValueError, match="does not exist"):
        request_service.create_domain_request(
            room_number="305",
            request_type="extra_towels",
            business_id="hotel",
            client_id="marriott"
        )

    # Ensure no request was created for either tenant
    assert len(
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    ) == 0

    assert len(
        services["request_repository"].list_by_tenant(
            "hotel",
            "marriott"
        )
    ) == 0



# def test_valid_service_request_lifecycle(services):

#     request_service = services["request_service"]

#     # Create request
#     request = request_service.create_domain_request(
#         room_number="305",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="taj"
#     )

#     # PENDING -> IN_PROGRESS
#     start_result = request_service.update_domain_status(
#         request_id=request.request_id,
#         new_status=ServiceRequestStatus.IN_PROGRESS,
#         business_id="hotel",
#         client_id="taj"
#     )

#     assert start_result["success"] is True
#     assert (
#         start_result["request"]["status"]
#         == "in_progress"
#     )

#     # IN_PROGRESS -> RESOLVED
#     resolve_result = request_service.update_domain_status(
#         request_id=request.request_id,
#         new_status=ServiceRequestStatus.RESOLVED,
#         business_id="hotel",
#         client_id="taj"
#     )

#     assert resolve_result["success"] is True
#     assert (
#         resolve_result["request"]["status"]
#         == "completed"
#     )

#     # Verify persisted domain record
#     stored_request = services["request_repository"].get_by_id(
#         request.request_id,
#         "hotel",
#         "taj"
#     )

#     assert stored_request.status == ServiceRequestStatus.RESOLVED
#     assert stored_request.resolved_at is not None
#     assert stored_request.resolved_by_id is not None


def test_invalid_service_request_transition(services):

    request_service = services["request_service"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.RESOLVED,
        business_id="hotel",
        client_id="taj"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == ServiceRequestStatus.PENDING

    # Confirm that the stored record remains unchanged
    stored_request = services["request_repository"].get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.PENDING
    assert stored_request.resolved_at is None


# def test_resolved_request_cannot_be_reopened(services):

#     request_service = services["request_service"]

#     request = request_service.create_domain_request(
#         room_number="305",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="taj"
#     )

#     # First resolve the request through valid transitions
#     request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.IN_PROGRESS,
#         "hotel",
#         "taj"
#     )

#     request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.RESOLVED,
#         "hotel",
#         "taj"
#     )

#     # Attempt to reopen it
#     result = request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.IN_PROGRESS,
#         "hotel",
#         "taj"
#     )

#     assert result["success"] is False
#     assert result["reason"] == "invalid_transition"
#     assert result["current_status"] == ServiceRequestStatus.RESOLVED

#     stored_request = services["request_repository"].get_by_id(
#         request.request_id,
#         "hotel",
#         "taj"
#     )

#     assert stored_request.status == ServiceRequestStatus.RESOLVED



def test_service_request_data_integrity_after_updates(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    # Create a request
    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces",
        display_text="2 extra towels",
        description="Guest needs two additional towels"
    )

    # Save original values
    original_request_id = request.request_id
    original_room_id = request.room_id
    original_business_id = request.business_id
    original_client_id = request.client_id
    original_created_at = request.created_at
    original_description = request.description
    original_quantity = request.quantity

    # Move to IN_PROGRESS
    result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj"
    )

    assert result["success"] is True

    updated_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    # Verify identity and relationships are unchanged
    assert updated_request.request_id == original_request_id
    assert updated_request.room_id == original_room_id

    # Verify tenant ownership is unchanged
    assert updated_request.business_id == original_business_id
    assert updated_request.client_id == original_client_id

    # Verify original request data is unchanged
    assert updated_request.created_at == original_created_at
    assert updated_request.description == original_description
    assert updated_request.quantity == original_quantity

    # Verify only the intended lifecycle fields changed
    assert updated_request.status == ServiceRequestStatus.IN_PROGRESS
    assert updated_request.updated_at >= original_created_at
    assert updated_request.resolved_at is None
    assert updated_request.resolved_by_id is None

def test_service_request_record_is_immutable(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    with pytest.raises(Exception):
        request.status = ServiceRequestStatus.RESOLVED


from uuid import uuid4


def test_update_nonexistent_request(services):

    result = services["request_service"].update_domain_status(
        request_id=uuid4(),
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj"
    )

    assert result["success"] is False
    assert result["reason"] == "request_not_found"


def test_update_request_from_another_tenant(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="marriott"
    )

    assert result["success"] is False
    assert result["reason"] == "request_not_found"

    # Original tenant's record must remain unchanged
    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.PENDING



# def test_resolution_metadata_consistency(services):

#     request_service = services["request_service"]
#     request_repository = services["request_repository"]

#     request = request_service.create_domain_request(
#         room_number="305",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="taj"
#     )

#     request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.IN_PROGRESS,
#         "hotel",
#         "taj"
#     )

#     result = request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.RESOLVED,
#         "hotel",
#         "taj"
#     )

#     assert result["success"] is True

#     stored_request = request_repository.get_by_id(
#         request.request_id,
#         "hotel",
#         "taj"
#     )

#     assert stored_request.resolved_at is not None
#     assert stored_request.resolved_by_id is not None

#     assert stored_request.resolved_at >= stored_request.created_at
#     assert stored_request.updated_at == stored_request.resolved_at


def test_awaiting_verification_cannot_be_reached_yet(services):

    request_service = services["request_service"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.AWAITING_VERIFICATION,
        "hotel",
        "taj"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == ServiceRequestStatus.PENDING


# def test_awaiting_verification_has_no_allowed_transition(services):

#     request_service = services["request_service"]
#     request_repository = services["request_repository"]

#     request = request_service.create_domain_request(
#         room_number="305",
#         request_type="extra_towels",
#         business_id="hotel",
#         client_id="taj"
#     )

#     awaiting_request = request.model_copy(
#         update={
#             "status": ServiceRequestStatus.AWAITING_VERIFICATION
#         }
#     )

#     awaiting_request = ServiceRequestRecord.model_validate(
#         awaiting_request.model_dump()
#     )

#     request_repository.update(request, awaiting_request)

#     result = request_service.update_domain_status(
#         request.request_id,
#         ServiceRequestStatus.IN_PROGRESS,
#         "hotel",
#         "taj"
#     )

#     assert result["success"] is False
#     assert result["reason"] == "invalid_transition"
#     assert (
#         result["current_status"]
#         == ServiceRequestStatus.AWAITING_VERIFICATION
#     )


def test_cancellation_is_not_yet_supported(services):

    request_service = services["request_service"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.CANCELLED,
        "hotel",
        "taj"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == ServiceRequestStatus.PENDING



def test_cancelled_request_requires_cancellation_metadata(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["status"] = ServiceRequestStatus.CANCELLED

    # Intentionally leave cancellation metadata missing
    invalid_data["cancelled_at"] = None
    invalid_data["cancelled_by_type"] = None
    invalid_data["cancelled_by_id"] = None
    invalid_data["cancellation_reason"] = None

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)




def test_non_cancelled_request_rejects_cancellation_metadata(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["cancelled_by_type"] = RequestActorType.STAFF

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)



def test_updated_at_cannot_precede_created_at(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["updated_at"] = (
        request.created_at - timedelta(minutes=5)
    )

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_resolved_at_cannot_precede_created_at(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data.update({
        "status": ServiceRequestStatus.RESOLVED,
        "resolved_at": request.created_at - timedelta(minutes=5),
        "resolved_by_id": "staff-123"
    })

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_naive_timestamp_is_rejected(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["created_at"] = datetime(2026, 11, 30, 10, 0, 0)

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_unknown_status_is_rejected(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status="something_invalid",
        business_id="hotel",
        client_id="taj"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_status"

    # Invalid input must not modify the stored request
    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.PENDING


def test_awaiting_verification_requires_submission_metadata(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["status"] = ServiceRequestStatus.AWAITING_VERIFICATION

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_rework_metadata_requires_all_fields(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["rework_requested_at"] = datetime.now(timezone.utc)
    invalid_data["rework_requested_by_id"] = "staff-123"

    # Deliberately omit rework_reason

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_verification_actor_requires_timestamp(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    invalid_data = request.model_dump()

    invalid_data["verification_requested_by_id"] = "staff-123"

    with pytest.raises(ValidationError):
        ServiceRequestRecord.model_validate(invalid_data)


def test_submit_request_for_verification(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    # Start handling
    start_result = request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    assert start_result["success"] is True

    # Submit for verification
    result = request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-123"
    )

    assert result["success"] is True

    # Inspect actual domain record
    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert (
        stored_request.status
        == ServiceRequestStatus.AWAITING_VERIFICATION
    )

    assert stored_request.verification_requested_at is not None

    assert (
        stored_request.verification_requested_by_id
        == "staff-123"
    )

    assert stored_request.verified_at is None
    assert stored_request.verified_by_id is None



def test_pending_request_cannot_be_submitted_for_verification(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = services["request_service"].submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-123"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == "pending"



def test_successful_service_request_verification(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    # Start handling
    request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    # Submit for verification
    request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    # Verify
    result = request_service.verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        verified_by_id="reception-456",
        verification_note="Guest confirmed receipt of towels"
    )

    assert result["success"] is True
    assert result["request"]["status"] == "completed"

    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.RESOLVED

    assert stored_request.verified_at is not None
    assert stored_request.verified_by_id == "reception-456"

    assert stored_request.resolved_at is not None
    assert stored_request.resolved_by_id == "reception-456"

    assert (
        stored_request.verification_note
        == "Guest confirmed receipt of towels"
    )


def test_pending_request_cannot_be_verified(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = services["request_service"].verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        verified_by_id="reception-456"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == "pending"



def test_another_tenant_cannot_verify_request(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    request_service = services["request_service"]

    request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    result = request_service.verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="marriott",
        verified_by_id="reception-456"
    )

    assert result["success"] is False
    assert result["reason"] == "request_not_found"


def test_rejected_verification_returns_request_to_progress(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces"
    )

    request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    result = request_service.reject_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        rejected_by_id="reception-456",
        rework_reason="Only one towel was delivered; two were requested."
    )

    assert result["success"] is True

    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.IN_PROGRESS

    assert stored_request.rework_requested_at is not None
    assert stored_request.rework_requested_by_id == "reception-456"

    assert stored_request.rework_reason == (
        "Only one towel was delivered; two were requested."
    )

    # Previous submission information remains available
    assert stored_request.verification_requested_at is not None
    assert stored_request.verification_requested_by_id == "staff-123"

    assert stored_request.verified_at is None
    assert stored_request.resolved_at is None


def test_pending_request_cannot_have_verification_rejected(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    result = services["request_service"].reject_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        rejected_by_id="reception-456",
        rework_reason="Incomplete work"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"
    assert result["current_status"] == "pending"


def test_reject_verification_requires_reason(services):

    request_service = services["request_service"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    result = request_service.reject_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        rejected_by_id="reception-456",
        rework_reason="   "
    )

    assert result["success"] is False
    assert result["reason"] == "rework_reason_required"



def test_request_can_be_resubmitted_after_rework(services):

    request_service = services["request_service"]
    request_repository = services["request_repository"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    request_service.update_domain_status(
        request.request_id,
        ServiceRequestStatus.IN_PROGRESS,
        "hotel",
        "taj"
    )

    # First submission
    request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    # First verification fails
    request_service.reject_verification(
        request.request_id,
        "hotel",
        "taj",
        "reception-456",
        "One towel was missing"
    )

    # Rework completed; submit again
    second_submission = request_service.submit_for_verification(
        request.request_id,
        "hotel",
        "taj",
        "staff-123"
    )

    assert second_submission["success"] is True

    # Second verification succeeds
    result = request_service.verify_request(
        request.request_id,
        "hotel",
        "taj",
        "reception-456",
        "Both towels delivered successfully"
    )

    assert result["success"] is True

    stored_request = request_repository.get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    assert stored_request.status == ServiceRequestStatus.RESOLVED
    assert stored_request.verified_by_id == "reception-456"
    assert stored_request.rework_reason == "One towel was missing"
    assert stored_request.verified_at is not None
    assert stored_request.resolved_at is not None




def test_cancelled_request_rejects_blank_cancellation_reason(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    now = datetime.now(timezone.utc)

    invalid_data = request.model_dump()

    invalid_data.update({
        "status": ServiceRequestStatus.CANCELLED,
        "cancelled_at": now,
        "cancelled_by_type": RequestActorType.STAFF,
        "cancelled_by_id": "staff_102",
        "cancellation_reason": "   "
    })

    with pytest.raises(
        ValidationError,
        match="Cancellation reason cannot be empty"
    ):
        ServiceRequestRecord.model_validate(invalid_data)


def test_cancelled_request_rejects_blank_cancellation_actor_id(services):

    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    print(
        ServiceRequestRecord
        .__pydantic_decorators__
        .model_validators
        .keys()
    )

    now = datetime.now(timezone.utc)

    invalid_data = request.model_dump()

    invalid_data.update({
        "status": ServiceRequestStatus.CANCELLED,
        "cancelled_at": now,
        "cancelled_by_type": RequestActorType.STAFF,
        "cancelled_by_id": "   ",
        "cancellation_reason": "Guest no longer needs the item"
    })

    with pytest.raises(
        ValidationError,
        match="Cancellation actor ID cannot be empty"
    ):
        ServiceRequestRecord.model_validate(invalid_data)









def create_test_request(services):
    return services["request_service"].create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )





def test_cancel_pending_request(services):
    request = create_test_request(services)

    result = services["request_service"].cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_101",
        cancellation_reason="Guest no longer needs the towels"
    )

    assert result["success"] is True
    assert result["request"]["status"] == "cancelled"


def test_cancel_in_progress_request(services):
    request = create_test_request(services)
    service = services["request_service"]

    started = service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj"
    )

    assert started["success"] is True

    result = service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_101",
        cancellation_reason="Guest changed their mind"
    )

    assert result["success"] is True
    assert result["request"]["status"] == "cancelled"



def test_cancel_awaiting_verification_request(services):
    request = create_test_request(services)
    service = services["request_service"]

    # Move request into IN_PROGRESS.
    service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj"
    )

    # Submit for verification.
    submitted = service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff_101"
    )

    assert submitted["success"] is True

    # Retrieve the record before cancellation.
    record_before = services["request_repository"].get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    original_verification_requested_at = (
        record_before.verification_requested_at
    )

    original_verification_requested_by_id = (
        record_before.verification_requested_by_id
    )

    # Cancel the request.
    result = service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_102",
        cancellation_reason="Guest no longer requires the service"
    )

    assert result["success"] is True
    assert result["request"]["status"] == "cancelled"

    # Retrieve the persisted record after cancellation.
    record_after = services["request_repository"].get_by_id(
        request.request_id,
        "hotel",
        "taj"
    )

    # Verify cancellation metadata.
    assert record_after.status == ServiceRequestStatus.CANCELLED
    assert record_after.cancelled_at is not None
    assert record_after.cancelled_by_type == RequestActorType.STAFF
    assert record_after.cancelled_by_id == "staff_102"
    assert record_after.cancellation_reason == (
        "Guest no longer requires the service"
    )

    # Verify that submission history was preserved.
    assert (
        record_after.verification_requested_at
        == original_verification_requested_at
    )

    assert (
        record_after.verification_requested_by_id
        == original_verification_requested_by_id
    )

    # Verification was submitted, but never approved.
    assert record_after.verified_at is None
    assert record_after.verified_by_id is None
    assert record_after.resolved_at is None
    assert record_after.resolved_by_id is None



def test_resolved_request_cannot_be_cancelled(services):
    request = create_test_request(services)
    service = services["request_service"]

    service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj"
    )

    service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff_101"
    )

    service.verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        verified_by_id="supervisor_101",
        verification_note="Work completed successfully"
    )

    result = service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_102",
        cancellation_reason="Trying to cancel resolved request"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"


def test_already_cancelled_request_cannot_be_cancelled_again(services):
    request = create_test_request(services)
    service = services["request_service"]

    first_result = service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_101",
        cancellation_reason="Guest no longer needs the service"
    )

    assert first_result["success"] is True

    second_result = service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_102",
        cancellation_reason="Trying to cancel again"
    )

    assert second_result["success"] is False
    assert second_result["reason"] == "invalid_transition"


def test_cancellation_rejects_empty_reason(services):
    request = create_test_request(services)

    result = services["request_service"].cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_101",
        cancellation_reason="   "
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_cancellation_reason"


def test_cancellation_rejects_blank_actor_id(services):
    request = create_test_request(services)

    result = services["request_service"].cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="   ",
        cancellation_reason="Guest no longer needs the service"
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_actor_id"


def test_another_tenant_cannot_cancel_request(services):
    request = create_test_request(services)

    result = services["request_service"].cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="another_hotel",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff_101",
        cancellation_reason="Attempt from another tenant"
    )

    assert result["success"] is False
    assert result["reason"] == "request_not_found"


def test_creating_request_generates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    assert len(activities) == 1

    activity = activities[0]

    assert activity.action == "created"
    assert activity.category == ActivityCategory.SERVICE_REQUEST
    assert activity.actor_type == ActivityActorType.SYSTEM
    assert activity.entity_id == str(request.request_id)
    assert activity.changes["status"]["old"] is None
    assert activity.changes["status"]["new"] == "pending"


def test_updating_request_status_creates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    assert result["success"] is True

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    assert len(activities) == 2

    status_activity = next(
        activity
        for activity in activities
        if activity.action == "status_changed"
    )

    assert status_activity.changes["status"]["old"] == "pending"
    assert status_activity.changes["status"]["new"] == "in_progress"


def test_invalid_transition_does_not_create_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    # First move PENDING -> IN_PROGRESS.
    first_result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    assert first_result["success"] is True

    # IN_PROGRESS -> RESOLVED is not an allowed ordinary transition.
    second_result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.RESOLVED,
        business_id="hotel",
        client_id="taj",
    )

    assert second_result["success"] is False
    assert second_result["reason"] == "invalid_transition"

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # One creation event + one successful status transition.
    assert len(activities) == 2


def test_submit_for_verification_creates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    # Move request to IN_PROGRESS first.
    start_result = request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    assert start_result["success"] is True

    result = request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-101",
    )

    assert result["success"] is True

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # Creation + status change + verification submission.
    assert len(activities) == 3

    submission_activity = next(
        activity
        for activity in activities
        if activity.action == "submitted_for_verification"
    )

    assert submission_activity.changes["status"]["old"] == "in_progress"
    assert (
        submission_activity.changes["status"]["new"]
        == "awaiting_verification"
    )
    assert submission_activity.metadata["submitted_by_id"] == "staff-101"


def test_invalid_verification_submission_does_not_create_activity(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    # Request remains PENDING.
    request = create_test_request(services)

    result = request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-101",
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # Only the original creation activity should exist.
    assert len(activities) == 1
    assert activities[0].action == "created"


def test_verify_request_creates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    # PENDING -> IN_PROGRESS
    request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    # IN_PROGRESS -> AWAITING_VERIFICATION
    request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-101",
    )

    # AWAITING_VERIFICATION -> RESOLVED
    result = request_service.verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        verified_by_id="manager-101",
        verification_note="Guest request fulfilled successfully",
    )

    assert result["success"] is True

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # Creation + start + submission + approval.
    assert len(activities) == 4

    verification_activity = next(
        activity
        for activity in activities
        if activity.action == "verification_approved"
    )

    assert (
        verification_activity.changes["status"]["old"]
        == "awaiting_verification"
    )
    assert verification_activity.changes["status"]["new"] == "resolved"

    assert (
        verification_activity.metadata["verified_by_id"]
        == "manager-101"
    )
    assert (
        verification_activity.metadata["verification_note"]
        == "Guest request fulfilled successfully"
    )

def test_invalid_verification_does_not_create_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    # Request is still PENDING.
    result = request_service.verify_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        verified_by_id="manager-101",
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_transition"

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    assert len(activities) == 1
    assert activities[0].action == "created"


def test_reject_verification_creates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    # PENDING -> IN_PROGRESS
    request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    # IN_PROGRESS -> AWAITING_VERIFICATION
    request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-101",
    )

    # AWAITING_VERIFICATION -> IN_PROGRESS
    result = request_service.reject_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        rejected_by_id="manager-101",
        rework_reason="Room amenities were not replenished",
    )

    assert result["success"] is True

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # Creation + start + submission + rejection.
    assert len(activities) == 4

    rejection_activity = next(
        activity
        for activity in activities
        if activity.action == "verification_rejected"
    )

    assert (
        rejection_activity.changes["status"]["old"]
        == "awaiting_verification"
    )
    assert rejection_activity.changes["status"]["new"] == "in_progress"

    assert (
        rejection_activity.reason
        == "Room amenities were not replenished"
    )
    assert (
        rejection_activity.metadata["rejected_by_id"]
        == "manager-101"
    )


def test_rejection_without_reason_does_not_create_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    request_service.update_domain_status(
        request_id=request.request_id,
        new_status=ServiceRequestStatus.IN_PROGRESS,
        business_id="hotel",
        client_id="taj",
    )

    request_service.submit_for_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        submitted_by_id="staff-101",
    )

    result = request_service.reject_verification(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        rejected_by_id="manager-101",
        rework_reason="   ",
    )

    assert result["success"] is False
    assert result["reason"] == "rework_reason_required"

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    # Creation + start + submission. No rejection activity.
    assert len(activities) == 3
    assert all(
        activity.action != "verification_rejected"
        for activity in activities
    )


def test_cancel_request_creates_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    result = request_service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff-101",
        cancellation_reason="Guest no longer requires the service",
    )

    assert result["success"] is True

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    assert len(activities) == 2

    cancellation_activity = next(
        activity
        for activity in activities
        if activity.action == "cancelled"
    )

    assert cancellation_activity.actor_type == ActivityActorType.SYSTEM
    assert cancellation_activity.actor_id == DEVELOPMENT_ACTOR_ID

    assert cancellation_activity.staff_id is None

    assert cancellation_activity.metadata["cancelled_by_type"] == "staff"
    assert cancellation_activity.metadata["cancelled_by_id"] == "staff-101"

    assert cancellation_activity.changes["status"]["old"] == "pending"
    assert cancellation_activity.changes["status"]["new"] == "cancelled"

    assert (
        cancellation_activity.reason
        == "Guest no longer requires the service"
    )


def test_invalid_cancellation_does_not_create_activity_log(services):
    request_service = services["request_service"]
    activity_repository = services["activity_log_repository"]

    request = create_test_request(services)

    result = request_service.cancel_domain_request(
        request_id=request.request_id,
        business_id="hotel",
        client_id="taj",
        cancelled_by_type=RequestActorType.STAFF,
        cancelled_by_id="staff-101",
        cancellation_reason="   ",
    )

    assert result["success"] is False
    assert result["reason"] == "invalid_cancellation_reason"

    activities = activity_repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(request.request_id),
    )

    assert len(activities) == 1
    assert activities[0].action == "created"






def assert_request_rejected_without_side_effects(services):

    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    activity_logs = (
        services["activity_log_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 0
    assert len(activity_logs) == 0



def test_create_domain_request_with_valid_room(services):

    request_service = services["request_service"]
    room = services["room"]
    actor_context = services["actor_context"]

    request = request_service.create_domain_request(
        room_number="305",
        location_id=None,
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces",
        display_text="2 extra towels",
        actor_context=actor_context,
    )

    assert isinstance(request, ServiceRequestRecord)

    assert request.request_id is not None

    assert request.room_id == room.room_id
    assert request.location_id is None

    assert request.business_id == "hotel"
    assert request.client_id == "taj"

    assert request.status == ServiceRequestStatus.PENDING

    assert request.request_type == "extra_towels"
    assert request.quantity == 2
    assert request.unit == "pieces"
    assert request.display_text == "2 extra towels"

    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 1
    assert stored_requests[0].request_id == request.request_id

    activity_logs = (
        services["activity_log_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(activity_logs) == 1



def test_create_domain_request_with_valid_location(services):

    request_service = services["request_service"]
    location = services["location"]

    request = request_service.create_domain_request(
        room_number=None,
        location_id=location.location_id,
        request_type="lobby_cleaning",
        business_id="hotel",
        client_id="taj",
        display_text="Clean the lobby"
    )

    assert isinstance(request, ServiceRequestRecord)

    assert request.room_id is None
    assert request.location_id == location.location_id

    assert request.business_id == "hotel"
    assert request.client_id == "taj"

    assert request.status == ServiceRequestStatus.PENDING

    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 1
    assert stored_requests[0].request_id == request.request_id

    activity_logs = (
        services["activity_log_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(activity_logs) == 1



def test_create_domain_request_with_missing_location(services):

    request_service = services["request_service"]

    with pytest.raises(ValueError):

        request_service.create_domain_request(
            room_number=None,
            location_id=uuid4(),
            request_type="lobby_cleaning",
            business_id="hotel",
            client_id="taj"
        )

    assert_request_rejected_without_side_effects(services)



def test_create_domain_request_with_inactive_location(services):

    request_service = services["request_service"]
    location_service = services["location_service"]
    location = services["location"]

    location_service.deactivate_location(
        location_id=location.location_id,
        business_id="hotel",
        client_id="taj"
    )

    with pytest.raises(ValueError):

        request_service.create_domain_request(
            room_number=None,
            location_id=location.location_id,
            request_type="lobby_cleaning",
            business_id="hotel",
            client_id="taj"
        )

    assert_request_rejected_without_side_effects(services)



def test_create_domain_request_with_cross_tenant_location(services):

    request_service = services["request_service"]
    location_service = services["location_service"]

    other_location = location_service.create_location(
        business_id="hotel",
        client_id="other_client",
        name="Other Client Lobby",
        location_type=LocationType.PUBLIC_AREA
    )

    with pytest.raises(ValueError):

        request_service.create_domain_request(
            room_number=None,
            location_id=other_location.location_id,
            request_type="lobby_cleaning",
            business_id="hotel",
            client_id="taj"
        )

    assert_request_rejected_without_side_effects(services)



def test_create_domain_request_with_both_targets(services):

    request_service = services["request_service"]
    location = services["location"]

    with pytest.raises(ValueError):

        request_service.create_domain_request(
            room_number="305",
            location_id=location.location_id,
            request_type="extra_towels",
            business_id="hotel",
            client_id="taj"
        )

    assert_request_rejected_without_side_effects(services)



def test_create_domain_request_without_any_target(services):

    request_service = services["request_service"]

    with pytest.raises(ValueError):

        request_service.create_domain_request(
            room_number=None,
            location_id=None,
            request_type="general_request",
            business_id="hotel",
            client_id="taj"
        )

    assert_request_rejected_without_side_effects(services)


def test_create_domain_request_with_valid_parent(services):

    request_service = services["request_service"]
    room = services["room"]

    parent = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj",
        quantity=2,
        unit="pieces"
    )

    child = request_service.create_domain_request(
        room_number="305",
        request_type="additional_towels",
        business_id="hotel",
        client_id="taj",
        parent_request_id=parent.request_id
    )

    assert child.parent_request_id == parent.request_id

    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 2



def test_create_domain_request_with_missing_parent(services):

    request_service = services["request_service"]

    with pytest.raises(ValueError):
        request_service.create_domain_request(
            room_number="305",
            request_type="additional_towels",
            business_id="hotel",
            client_id="taj",
            parent_request_id=uuid4()
        )

    stored_requests = (
        services["request_repository"].list_by_tenant(
            "hotel",
            "taj"
        )
    )

    assert len(stored_requests) == 0


def test_create_domain_request_with_cross_tenant_parent(services):

    request_service = services["request_service"]

    parent = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    with pytest.raises(ValueError):
        request_service.create_domain_request(
            room_number="305",
            request_type="additional_towels",
            business_id="hotel",
            client_id="another_client",
            parent_request_id=parent.request_id
        )

    assert len(
        services["request_repository"].list_by_tenant(
            "hotel",
            "another_client"
        )
    ) == 0