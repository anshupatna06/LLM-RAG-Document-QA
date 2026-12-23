
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import ValidationError

from agent.rooms import (
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
)


now = datetime.now(timezone.utc)

base_data = {
    "room_id": uuid4(),
    "business_id": "hotel",
    "client_id": "gardenia",
    "room_number": "305",

    "room_type_id": None,
    "location_id": None,
    

    "occupancy_status": OccupancyStatus.VACANT,
    "housekeeping_status": HousekeepingStatus.READY,
    "availability_status": RoomAvailabilityStatus.AVAILABLE,

    "availability_updated_at": now,
    "status_updated_at": now,

    "created_at": now,
    "updated_at": now,
}


def test_valid_room():

    room = RoomRecord(**base_data)

    assert room.room_number == "305"
    assert room.occupancy_status == OccupancyStatus.VACANT

    print("PASS: Valid room accepted")


def test_empty_room_number():

    data = base_data.copy()
    data["room_number"] = "   "

    try:
        RoomRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Empty room number rejected")


def test_out_of_order_without_reason():

    data = base_data.copy()

    data["availability_status"] = RoomAvailabilityStatus.OUT_OF_ORDER
    data["out_of_order_since"] = now

    try:
        RoomRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Out-of-order room without reason rejected")


def test_out_of_order_without_timestamp():

    data = base_data.copy()

    data["availability_status"] = RoomAvailabilityStatus.OUT_OF_ORDER
    data["out_of_order_reason"] = "AC maintenance"

    try:
        RoomRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Out-of-order room without timestamp rejected")


def test_available_room_with_out_of_order_reason():

    data = base_data.copy()
    data["out_of_order_reason"] = "AC maintenance"

    try:
        RoomRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Inconsistent availability data rejected")


def test_naive_timestamp():

    data = base_data.copy()
    data["created_at"] = datetime.now()

    try:
        RoomRecord(**data)
        raise AssertionError("Expected validation failure")

    except ValidationError:
        print("PASS: Naive timestamp rejected")


if __name__ == "__main__":

    test_valid_room()
    test_empty_room_number()
    test_out_of_order_without_reason()
    test_out_of_order_without_timestamp()
    test_available_room_with_out_of_order_reason()
    test_naive_timestamp()

    print("\nAll RoomRecord tests completed.")
