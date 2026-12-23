
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import ValidationError
from agent.service_requests import ServiceRequestCreate, ServiceRequestStatusUpdate

from agent.service_requests import (
    ServiceRequestRecord,
    ServiceRequestStatus,
    RequestPriority,
    PrioritySource,
    RequestActorType,
)


now = datetime.now(timezone.utc)

# Common valid record data
base_data = {
    "request_id": uuid4(),
    "business_id": "hotel",
    "client_id": "gardenia",

    "room_id": uuid4(),
    "location_id": None,
    "location_details": "Near the bathroom",

    "category": "housekeeping",
    "request_type": "extra_towels",
    "description": "Please send two extra towels",

    "quantity": 2,
    "unit": "pieces",
    "display_text": "2 extra towels",

    "priority": RequestPriority.NORMAL,
    "priority_source": PrioritySource.SYSTEM,

    "status": ServiceRequestStatus.PENDING,

    "created_by_type": RequestActorType.GUEST,
    "created_by_id": "guest-session-123",

    "created_at": now,
    "updated_at": now,
}


def test_valid_record():

    record = ServiceRequestRecord(**base_data)

    assert record.status == ServiceRequestStatus.PENDING

    print("PASS: Valid record accepted")


def test_missing_primary_target():

    data = base_data.copy()
    data["room_id"] = None

    try:
        ServiceRequestRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Missing target rejected")


def test_both_targets():

    data = base_data.copy()
    data["location_id"] = uuid4()

    try:
        ServiceRequestRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Both targets rejected")


def test_invalid_quantity():

    data = base_data.copy()
    data["quantity"] = 0

    try:
        ServiceRequestRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Invalid quantity rejected")


def test_resolved_without_resolver():

    data = base_data.copy()

    data["status"] = ServiceRequestStatus.RESOLVED
    data["resolved_at"] = now
    data["resolved_by_id"] = None

    try:
        ServiceRequestRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Resolved request without resolver rejected")


def test_cancelled_without_reason():

    data = base_data.copy()

    data["status"] = ServiceRequestStatus.CANCELLED
    data["cancelled_at"] = now
    data["cancelled_by_type"] = RequestActorType.STAFF
    data["cancelled_by_id"] = "staff-123"
    data["cancellation_reason"] = None

    try:
        ServiceRequestRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Cancelled request without reason rejected")



def test_create_request_with_legacy_frontend_fields():

    data = {
        "room": "305",
        "request": "extra_towels",
        "quantity": 2,
        "unit": "pieces",
        "display_text": "2 extra towels"
    }

    request = ServiceRequestCreate(**data)

    assert request.room_number == "305"
    assert request.request_type == "extra_towels"
    assert request.category == "extra_towels"
    assert request.description == "2 extra towels"

    print("PASS: Legacy frontend payload accepted")


def test_create_request_with_new_field_names():

    data = {
        "room_number": "305",
        "request_type": "extra_towels",
        "category": "housekeeping",
        "description": "Please send two towels",
        "quantity": 2
    }

    request = ServiceRequestCreate(**data)

    assert request.room_number == "305"
    assert request.category == "housekeeping"

    print("PASS: New field names accepted")


def test_create_location_request():

    location_id = uuid4()

    data = {
        "location_id": location_id,
        "request_type": "maintenance",
        "description": "Water leakage near reception"
    }

    request = ServiceRequestCreate(**data)

    assert request.location_id == location_id
    assert request.room_number is None

    print("PASS: Location request accepted")


def test_both_targets_rejected():

    data = {
        "room_number": "305",
        "location_id": uuid4(),
        "request_type": "extra_towels"
    }

    try:
        ServiceRequestCreate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Both targets rejected")


def test_missing_target_rejected():

    data = {
        "request_type": "extra_towels"
    }

    try:
        ServiceRequestCreate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Missing target rejected")


def test_empty_room_number_rejected():

    data = {
        "room_number": "",
        "request_type": "extra_towels"
    }

    try:
        ServiceRequestCreate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Empty room number rejected")





def test_valid_resolution_update():

    data = {
        "status": "resolved",
        "resolution_note": "Towels delivered"
    }

    update = ServiceRequestStatusUpdate(**data)

    assert update.status == ServiceRequestStatus.RESOLVED

    print("PASS: Valid resolution update accepted")


def test_valid_cancellation_update():

    data = {
        "status": "cancelled",
        "cancellation_reason": "Guest no longer needs towels"
    }

    update = ServiceRequestStatusUpdate(**data)

    assert update.status == ServiceRequestStatus.CANCELLED

    print("PASS: Valid cancellation update accepted")


def test_cancellation_without_reason():

    data = {
        "status": "cancelled"
    }

    try:
        ServiceRequestStatusUpdate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Cancellation without reason rejected")


def test_empty_cancellation_reason():

    data = {
        "status": "cancelled",
        "cancellation_reason": "   "
    }

    try:
        ServiceRequestStatusUpdate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Empty cancellation reason rejected")


def test_resolution_with_cancellation_reason():

    data = {
        "status": "resolved",
        "cancellation_reason": "Not required"
    }

    try:
        ServiceRequestStatusUpdate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Conflicting resolution details rejected")


def test_update_with_invalid_status():

    data = {
        "status": "completed"
    }

    try:
        ServiceRequestStatusUpdate(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Unknown status rejected")




if __name__ == "__main__":

    # test_valid_record()
    # test_missing_primary_target()
    # test_both_targets()
    # test_invalid_quantity()
    # test_resolved_without_resolver()
    # test_cancelled_without_reason()


    # test_create_request_with_legacy_frontend_fields()
    # test_create_request_with_new_field_names()
    # test_create_location_request()
    # test_both_targets_rejected()
    # test_missing_target_rejected()
    # test_empty_room_number_rejected()

    test_valid_resolution_update()
    test_valid_cancellation_update()
    test_cancellation_without_reason()
    test_empty_cancellation_reason()
    test_resolution_with_cancellation_reason()
    test_update_with_invalid_status()

    print("\nAll tests completed.")
