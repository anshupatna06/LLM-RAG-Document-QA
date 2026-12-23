
from uuid import uuid4
from datetime import datetime, timezone

from agent.service_requests import (
    ServiceRequestRecord,
    ServiceRequestStatus,
    RequestPriority,
    PrioritySource,
    RequestActorType,
    service_request_record_repository,
)


def create_test_record():

    now = datetime.now(timezone.utc)

    return ServiceRequestRecord(
        request_id=uuid4(),
        business_id="hotel",
        client_id="taj",

        room_id=uuid4(),

        category="housekeeping",
        request_type="extra_towels",
        description="2 extra towels",

        quantity=2,
        unit="pieces",
        display_text="2 extra towels",

        priority=RequestPriority.NORMAL,
        priority_source=PrioritySource.SYSTEM,

        status=ServiceRequestStatus.PENDING,

        created_by_type=RequestActorType.SYSTEM,
        created_by_id="system:development",

        created_at=now,
        updated_at=now
    )


def test_add_record():

    repository = service_request_record_repository
    repository.storage.clear()

    record = create_test_record()

    result = repository.add(record)

    assert result is record
    assert len(repository.storage) == 1

    print("Add record test passed")


def test_get_by_id():

    repository = service_request_record_repository
    repository.storage.clear()

    record = create_test_record()
    repository.add(record)

    result = repository.get_by_id(
        record.request_id,
        "hotel",
        "taj"
    )

    assert result == record

    print("Get by ID test passed")


def test_cross_tenant_isolation():

    repository = service_request_record_repository
    repository.storage.clear()

    record = create_test_record()
    repository.add(record)

    result = repository.get_by_id(
        record.request_id,
        "hotel",
        "gardenia"
    )

    assert result is None

    print("Cross tenant isolation test passed")


def test_list_by_tenant():

    repository = service_request_record_repository
    repository.storage.clear()

    record1 = create_test_record()
    record2 = create_test_record()

    repository.add(record1)
    repository.add(record2)

    results = repository.list_by_tenant(
        "hotel",
        "taj"
    )

    assert len(results) == 2

    print("List by tenant test passed")


if __name__ == "__main__":

    test_add_record()
    test_get_by_id()
    test_cross_tenant_isolation()
    test_list_by_tenant()
