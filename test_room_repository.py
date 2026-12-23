
from datetime import datetime, timezone
from uuid import uuid4

from agent.rooms import (
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
    InMemoryRoomRepository,
)


now = datetime.now(timezone.utc)


def create_room(room_number, business_id="hotel", client_id="gardenia"):

    return RoomRecord(
        room_id=uuid4(),
        business_id=business_id,
        client_id=client_id,
        room_number=room_number,

        room_type_id=None,
        location_id=None,
        floor="3",

        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.READY,
        availability_status=RoomAvailabilityStatus.AVAILABLE,

        availability_updated_at=now,
        status_updated_at=now,

        created_at=now,
        updated_at=now,
    )


def test_add_room():

    storage = []
    repository = InMemoryRoomRepository(storage)

    room = create_room("305")

    result = repository.add(room)

    assert len(storage) == 1
    assert result.room_number == "305"

    print("PASS: Room stored successfully")


def test_duplicate_room_number_rejected():

    repository = InMemoryRoomRepository([])

    room1 = create_room("305")
    room2 = create_room("305")

    repository.add(room1)

    try:
        repository.add(room2)
        raise AssertionError("Expected duplicate room failure")

    except ValueError:
        print("PASS: Duplicate room number rejected")


def test_same_number_different_client_allowed():

    repository = InMemoryRoomRepository([])

    room1 = create_room("305", client_id="gardenia")
    room2 = create_room("305", client_id="taj")

    repository.add(room1)
    repository.add(room2)

    assert len(repository.storage) == 2

    print("PASS: Same room number allowed for different clients")


def test_same_number_different_business_allowed():

    repository = InMemoryRoomRepository([])

    room1 = create_room("305", business_id="hotel")
    room2 = create_room("305", business_id="clinic")

    repository.add(room1)
    repository.add(room2)

    assert len(repository.storage) == 2

    print("PASS: Same room number allowed for different businesses")


def test_get_room_by_id():

    repository = InMemoryRoomRepository([])

    room = create_room("305")
    repository.add(room)

    result = repository.get_by_id(
        room.room_id,
        "hotel",
        "gardenia"
    )

    assert result is not None
    assert result.room_number == "305"

    print("PASS: Room retrieved by ID")


def test_cross_tenant_room_lookup_rejected():

    repository = InMemoryRoomRepository([])

    room = create_room("305")
    repository.add(room)

    result = repository.get_by_id(
        room.room_id,
        "hotel",
        "taj"
    )

    assert result is None

    print("PASS: Cross-tenant lookup rejected")


def test_get_by_room_number():

    repository = InMemoryRoomRepository([])

    room = create_room("305")
    repository.add(room)

    result = repository.get_by_number(
        "305",
        "hotel",
        "gardenia"
    )

    assert result is not None
    assert result.room_id == room.room_id

    print("PASS: Room retrieved by room number")


def test_list_rooms_by_tenant():

    repository = InMemoryRoomRepository([])

    repository.add(create_room("305"))
    repository.add(create_room("306"))
    repository.add(create_room("101", client_id="taj"))

    results = repository.list_by_tenant(
        "hotel",
        "gardenia"
    )

    assert len(results) == 2

    print("PASS: Tenant-specific room listing works")


if __name__ == "__main__":

    test_add_room()
    test_duplicate_room_number_rejected()
    test_same_number_different_client_allowed()
    test_same_number_different_business_allowed()
    test_get_room_by_id()
    test_cross_tenant_room_lookup_rejected()
    test_get_by_room_number()
    test_list_rooms_by_tenant()

    print("\nAll Room repository tests completed.")
