
from uuid import UUID

import pytest
from pydantic import ValidationError

from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService


@pytest.fixture
def activity_service():
    repository = InMemoryActivityLogRepository()
    service = ActivityLogService(repository)

    return {
        "service": service,
        "repository": repository,
    }


def log_test_activity(service, **overrides):
    data = {
        "business_id": "hotel",
        "client_id": "taj",
        "actor_type": ActivityActorType.STAFF,
        "actor_id": "staff-101",
        "staff_id": "staff-101",
        "action": "request_created",
        "category": ActivityCategory.SERVICE_REQUEST,
        "entity_type": "service_request",
        "entity_id": "request-101",
        "description": "A service request was created",
    }

    data.update(overrides)

    return service.log_activity(**data)


def test_log_activity_creates_and_persists_record(activity_service):
    service = activity_service["service"]
    repository = activity_service["repository"]

    activity = log_test_activity(service)

    assert activity.activity_id is not None
    assert activity.business_id == "hotel"
    assert activity.client_id == "taj"
    assert activity.action == "request_created"

    stored = repository.get_by_id(
        activity.activity_id,
        "hotel",
        "taj",
    )

    assert stored == activity


def test_log_activity_generates_unique_activity_ids(activity_service):
    service = activity_service["service"]

    first = log_test_activity(service)
    second = log_test_activity(service)

    assert first.activity_id != second.activity_id


def test_log_activity_generates_correlation_id(activity_service):
    service = activity_service["service"]

    activity = log_test_activity(service)

    assert isinstance(activity.correlation_id, UUID)


def test_log_activity_uses_supplied_correlation_id(activity_service):
    service = activity_service["service"]
    correlation_id = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")

    activity = log_test_activity(
        service,
        correlation_id=correlation_id,
    )

    assert activity.correlation_id == correlation_id


def test_log_activity_generates_aware_utc_timestamps(activity_service):
    service = activity_service["service"]

    activity = log_test_activity(service)

    assert activity.occurred_at.tzinfo is not None
    assert activity.created_at.tzinfo is not None

    assert activity.occurred_at.utcoffset().total_seconds() == 0
    assert activity.created_at.utcoffset().total_seconds() == 0

    assert activity.created_at == activity.occurred_at


def test_log_activity_preserves_changes_and_metadata(activity_service):
    service = activity_service["service"]

    changes = {
        "status": {
            "old": "pending",
            "new": "in_progress",
        }
    }

    metadata = {
        "source": "reception_dashboard",
        "priority": "high",
    }

    activity = log_test_activity(
        service,
        changes=changes,
        metadata=metadata,
        description="Request moved to in progress",
        reason="Staff started handling the request",
    )

    assert activity.changes["status"]["old"] == "pending"
    assert activity.changes["status"]["new"] == "in_progress"
    assert activity.metadata["source"] == "reception_dashboard"
    assert activity.reason == "Staff started handling the request"


def test_invalid_actor_identity_is_not_persisted(activity_service):
    service = activity_service["service"]
    repository = activity_service["repository"]

    # STAFF activity must have a matching staff_id.
    with pytest.raises(ValidationError):
        log_test_activity(
            service,
            staff_id=None,
        )

    assert repository.list_by_tenant("hotel", "taj") == []


def test_log_activity_keeps_tenant_information(activity_service):
    service = activity_service["service"]

    activity = log_test_activity(
        service,
        business_id="clinic",
        client_id="apollo",
    )

    assert activity.business_id == "clinic"
    assert activity.client_id == "apollo"



def test_log_activity_defaults_optional_actor_fields_to_none(activity_service):
    service = activity_service["service"]

    activity = log_test_activity(service)

    assert activity.user_id is None
    assert activity.platform_admin_id is None
    assert activity.guest_session_id is None
    assert activity.tenant_membership_id is None
    assert activity.tenant_membership_role is None




def test_log_activity_propagates_repository_failure(activity_service):
    service = activity_service["service"]

    def fail_add(activity):
        raise RuntimeError("Storage failure")

    service.repository.add = fail_add

    with pytest.raises(RuntimeError, match="Storage failure"):
        log_test_activity(service)