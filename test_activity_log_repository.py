
import pytest

from datetime import datetime, timezone, timedelta
from uuid import uuid4

from agent.activity_logs import (
    ActivityLogRecord,
    ActivityActorType,
    ActivityCategory
)

from agent.activity_log_repository import (
    InMemoryActivityLogRepository
)


# --------------------------------------------------
# Test helper
# --------------------------------------------------

def create_test_activity(**overrides):

    now = datetime.now(timezone.utc)

    data = {
        "activity_id": uuid4(),

        "business_id": "hotel",
        "client_id": "taj",

        "actor_type": ActivityActorType.STAFF,
        "actor_id": "staff_101",
        "staff_id": "staff_101",

        "action": "service_request_created",
        "category": ActivityCategory.SERVICE_REQUEST,

        "entity_type": "service_request",
        "entity_id": str(uuid4()),

        "description": "A new service request was created",

        "changes": None,
        "reason": None,
        "metadata": None,

        "correlation_id": uuid4(),

        "occurred_at": now,
        "created_at": now
    }

    data.update(overrides)

    return ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 1. Successfully add an activity
# --------------------------------------------------

def test_add_activity_record():

    repository = InMemoryActivityLogRepository()

    activity = create_test_activity()

    result = repository.add(activity)

    assert result == activity

    stored = repository.get_by_id(
        activity.activity_id,
        "hotel",
        "taj"
    )

    assert stored == activity


# --------------------------------------------------
# 2. Reject invalid record types
# --------------------------------------------------

def test_repository_rejects_invalid_record():

    repository = InMemoryActivityLogRepository()

    with pytest.raises(TypeError):
        repository.add({"action": "invalid_record"})


# --------------------------------------------------
# 3. Reject duplicate activity IDs
# --------------------------------------------------

def test_repository_rejects_duplicate_activity_id():

    repository = InMemoryActivityLogRepository()

    activity = create_test_activity()

    repository.add(activity)

    duplicate = create_test_activity(
        activity_id=activity.activity_id,
        action="another_action"
    )

    with pytest.raises(ValueError, match="already exists"):
        repository.add(duplicate)


# --------------------------------------------------
# 4. Retrieve an activity by ID
# --------------------------------------------------

def test_get_activity_by_id():

    repository = InMemoryActivityLogRepository()

    activity = create_test_activity()

    repository.add(activity)

    result = repository.get_by_id(
        activity.activity_id,
        "hotel",
        "taj"
    )

    assert result == activity


# --------------------------------------------------
# 5. Return None for a nonexistent activity
# --------------------------------------------------

def test_get_nonexistent_activity_returns_none():

    repository = InMemoryActivityLogRepository()

    result = repository.get_by_id(
        uuid4(),
        "hotel",
        "taj"
    )

    assert result is None


# --------------------------------------------------
# 6. Enforce tenant isolation during lookup
# --------------------------------------------------

def test_get_activity_enforces_tenant_isolation():

    repository = InMemoryActivityLogRepository()

    activity = create_test_activity()

    repository.add(activity)

    result = repository.get_by_id(
        activity.activity_id,
        "hotel",
        "another_hotel"
    )

    assert result is None


# --------------------------------------------------
# 7. List activities belonging to a tenant
# --------------------------------------------------

def test_list_activities_by_tenant():

    repository = InMemoryActivityLogRepository()

    activity_1 = create_test_activity()
    activity_2 = create_test_activity()

    another_tenant_activity = create_test_activity(
        client_id="gardenia"
    )

    repository.add(activity_1)
    repository.add(activity_2)
    repository.add(another_tenant_activity)

    result = repository.list_by_tenant(
        "hotel",
        "taj"
    )

    assert len(result) == 2

    assert all(
        record.business_id == "hotel"
        and record.client_id == "taj"
        for record in result
    )


# --------------------------------------------------
# 8. List activities belonging to a specific entity
# --------------------------------------------------

def test_list_activities_by_entity():

    repository = InMemoryActivityLogRepository()

    entity_id = str(uuid4())

    activity_1 = create_test_activity(
        entity_id=entity_id,
        action="service_request_created"
    )

    activity_2 = create_test_activity(
        entity_id=entity_id,
        action="verification_submitted"
    )

    unrelated_activity = create_test_activity()

    repository.add(activity_1)
    repository.add(unrelated_activity)
    repository.add(activity_2)

    result = repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=entity_id
    )

    assert len(result) == 2

    assert all(
        record.entity_id == entity_id
        for record in result
    )


# --------------------------------------------------
# 9. Return an empty list for nonexistent entity history
# --------------------------------------------------

def test_list_by_nonexistent_entity_returns_empty_list():

    repository = InMemoryActivityLogRepository()

    result = repository.list_by_entity(
        business_id="hotel",
        client_id="taj",
        entity_type="service_request",
        entity_id=str(uuid4())
    )

    assert result == []


# --------------------------------------------------
# 10. Retrieve activities by correlation ID
# --------------------------------------------------

def test_list_activities_by_correlation_id():

    repository = InMemoryActivityLogRepository()

    correlation_id = uuid4()

    activity_1 = create_test_activity(
        correlation_id=correlation_id
    )

    activity_2 = create_test_activity(
        correlation_id=correlation_id
    )

    unrelated_activity = create_test_activity()

    repository.add(activity_1)
    repository.add(unrelated_activity)
    repository.add(activity_2)

    result = repository.list_by_correlation_id(
        business_id="hotel",
        client_id="taj",
        correlation_id=correlation_id
    )

    assert len(result) == 2

    assert all(
        record.correlation_id == correlation_id
        for record in result
    )


# --------------------------------------------------
# 11. Enforce tenant isolation for correlation lookup
# --------------------------------------------------

def test_correlation_lookup_enforces_tenant_isolation():

    repository = InMemoryActivityLogRepository()

    correlation_id = uuid4()

    activity_1 = create_test_activity(
        correlation_id=correlation_id,
        client_id="taj"
    )

    activity_2 = create_test_activity(
        correlation_id=correlation_id,
        client_id="gardenia"
    )

    repository.add(activity_1)
    repository.add(activity_2)

    result = repository.list_by_correlation_id(
        business_id="hotel",
        client_id="taj",
        correlation_id=correlation_id
    )

    assert len(result) == 1
    assert result[0].client_id == "taj"


# --------------------------------------------------
# 12. Repository must not expose update/delete operations
# --------------------------------------------------

def test_repository_does_not_expose_mutation_operations():

    repository = InMemoryActivityLogRepository()

    assert not hasattr(repository, "update")
    assert not hasattr(repository, "delete")
    assert not hasattr(repository, "remove")



def test_list_by_tenant_returns_chronological_order():

    repository = InMemoryActivityLogRepository()

    now = datetime.now(timezone.utc)

    later_activity = create_test_activity(
        occurred_at=now + timedelta(minutes=10),
        created_at=now + timedelta(minutes=10)
    )

    earlier_activity = create_test_activity(
        occurred_at=now,
        created_at=now
    )

    repository.add(later_activity)
    repository.add(earlier_activity)

    result = repository.list_by_tenant(
        "hotel",
        "taj"
    )

    assert result[0].activity_id == earlier_activity.activity_id
    assert result[1].activity_id == later_activity.activity_id