
import pytest

from datetime import datetime, timezone, timedelta
from uuid import uuid4

from pydantic import ValidationError

from agent.activity_logs import (
    ActivityLogRecord,
    ActivityActorType,
    ActivityCategory
)


# --------------------------------------------------
# Test helper
# --------------------------------------------------

def create_activity_data(**overrides):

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

    return data


# --------------------------------------------------
# 1. Valid record creation
# --------------------------------------------------

def test_valid_activity_log_record():

    data = create_activity_data()

    record = ActivityLogRecord.model_validate(data)

    assert isinstance(record, ActivityLogRecord)
    assert record.business_id == "hotel"
    assert record.client_id == "taj"
    assert record.actor_id == "staff_101"
    assert record.action == "service_request_created"


@pytest.mark.parametrize(
    "actor_type,actor_id,actor_fields",
    [
        (
            ActivityActorType.STAFF,
            "staff_101",
            {"staff_id": "staff_101"}
        ),
        (
            ActivityActorType.GUEST,
            "guest_session_101",
            {"guest_session_id": "guest_session_101"}
        ),
        (
            ActivityActorType.PLATFORM_ADMIN,
            "admin_101",
            {"platform_admin_id": "admin_101"}
        ),
        (
            ActivityActorType.SYSTEM,
            "system:development",
            {}
        )
    ]
)
def test_valid_activity_record_for_each_actor_type(
    actor_type,
    actor_id,
    actor_fields
):

    data = create_activity_data(
        actor_type=actor_type,
        actor_id=actor_id,
        staff_id=None,
        guest_session_id=None,
        platform_admin_id=None
    )

    data.update(actor_fields)

    record = ActivityLogRecord.model_validate(data)

    assert record.actor_type == actor_type
    assert record.actor_id == actor_id


# --------------------------------------------------
# 2. Required string validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field_name",
    [
        "business_id",
        "client_id",
        "actor_id",
        "action",
        "entity_type",
        "entity_id",
        "description"
    ]
)
def test_required_string_fields_reject_empty_values(field_name):

    data = create_activity_data(**{field_name: "   "})

    with pytest.raises(ValidationError):
        ActivityLogRecord.model_validate(data)


def test_required_string_fields_are_stripped():

    data = create_activity_data(
        business_id=" hotel ",
        client_id=" taj ",
        actor_id=" staff_101 ",
        action=" service_request_created ",
        entity_type=" service_request ",
        entity_id=" request_101 ",
        description=" Request created "
    )

    record = ActivityLogRecord.model_validate(data)

    assert record.business_id == "hotel"
    assert record.client_id == "taj"
    assert record.actor_id == "staff_101"
    assert record.action == "service_request_created"
    assert record.entity_type == "service_request"
    assert record.entity_id == "request_101"
    assert record.description == "Request created"


def test_optional_string_fields_reject_whitespace():

    data = create_activity_data(
        reason="   "
    )

    with pytest.raises(ValidationError):
        ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 3. Actor identity consistency
# --------------------------------------------------

def test_staff_actor_requires_staff_id():

    data = create_activity_data(
        staff_id=None
    )

    with pytest.raises(
        ValidationError,
        match="Staff actors require staff_id"
    ):
        ActivityLogRecord.model_validate(data)


def test_guest_actor_requires_guest_session_id():

    data = create_activity_data(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest_session_101",
        staff_id=None,
        guest_session_id=None
    )

    with pytest.raises(
        ValidationError,
        match="Guest actors require guest_session_id"
    ):
        ActivityLogRecord.model_validate(data)


def test_platform_admin_requires_platform_admin_id():

    data = create_activity_data(
        actor_type=ActivityActorType.PLATFORM_ADMIN,
        actor_id="admin_101",
        staff_id=None,
        platform_admin_id=None
    )

    with pytest.raises(
        ValidationError,
        match="Platform administrators require platform_admin_id"
    ):
        ActivityLogRecord.model_validate(data)


def test_actor_id_must_match_staff_id():

    data = create_activity_data(
        actor_id="staff_101",
        staff_id="staff_202"
    )

    with pytest.raises(
        ValidationError,
        match="actor_id must match the actor-specific identity"
    ):
        ActivityLogRecord.model_validate(data)


def test_staff_actor_cannot_contain_guest_identity():

    data = create_activity_data(
        guest_session_id="guest_session_101"
    )

    with pytest.raises(
        ValidationError,
        match="Staff actors cannot contain other actor identities"
    ):
        ActivityLogRecord.model_validate(data)


def test_system_actor_cannot_contain_staff_identity():

    data = create_activity_data(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:development",
        staff_id="staff_101"
    )

    with pytest.raises(
        ValidationError,
        match="System actors cannot contain human actor identities"
    ):
        ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 4. Changes validation
# --------------------------------------------------

def test_valid_changes_structure():

    data = create_activity_data(
        changes={
            "status": {
                "old": "pending",
                "new": "in_progress"
            }
        }
    )

    record = ActivityLogRecord.model_validate(data)

    assert record.changes["status"]["old"] == "pending"
    assert record.changes["status"]["new"] == "in_progress"


def test_changes_reject_missing_old_value():

    data = create_activity_data(
        changes={
            "status": {
                "new": "in_progress"
            }
        }
    )

    with pytest.raises(
        ValidationError,
        match="Every change must contain exactly"
    ):
        ActivityLogRecord.model_validate(data)


def test_changes_reject_missing_new_value():

    data = create_activity_data(
        changes={
            "status": {
                "old": "pending"
            }
        }
    )

    with pytest.raises(
        ValidationError,
        match="Every change must contain exactly"
    ):
        ActivityLogRecord.model_validate(data)


def test_changes_reject_non_json_serializable_values():

    data = create_activity_data(
        changes={
            "timestamp": {
                "old": None,
                "new": datetime.now(timezone.utc)
            }
        }
    )

    with pytest.raises(
        ValidationError,
        match="Changes must contain JSON-serializable values"
    ):
        ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 5. Metadata validation
# --------------------------------------------------

def test_valid_metadata():

    data = create_activity_data(
        metadata={
            "room_number": "305",
            "attempt": 2,
            "automated": False
        }
    )

    record = ActivityLogRecord.model_validate(data)

    assert record.metadata["room_number"] == "305"
    assert record.metadata["attempt"] == 2


def test_metadata_rejects_non_json_serializable_values():

    data = create_activity_data(
        metadata={
            "timestamp": datetime.now(timezone.utc)
        }
    )

    with pytest.raises(
        ValidationError,
        match="Metadata must contain JSON-serializable values"
    ):
        ActivityLogRecord.model_validate(data)


def test_metadata_rejects_non_finite_numbers():

    data = create_activity_data(
        metadata={
            "score": float("nan")
        }
    )

    with pytest.raises(
        ValidationError,
        match="Metadata must contain JSON-serializable values"
    ):
        ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 6. Timestamp validation
# --------------------------------------------------

def test_naive_occurred_at_is_rejected():

    data = create_activity_data(
        occurred_at=datetime.now()
    )

    with pytest.raises(ValidationError):
        ActivityLogRecord.model_validate(data)


def test_naive_created_at_is_rejected():

    data = create_activity_data(
        created_at=datetime.now()
    )

    with pytest.raises(ValidationError):
        ActivityLogRecord.model_validate(data)


def test_timestamps_are_normalized_to_utc():

    offset = timezone(timedelta(hours=5, minutes=30))

    occurred_at = datetime(
        2026, 11, 30, 10, 0, tzinfo=offset
    )

    created_at = datetime(
        2026, 11, 30, 10, 5, tzinfo=offset
    )

    data = create_activity_data(
        occurred_at=occurred_at,
        created_at=created_at
    )

    record = ActivityLogRecord.model_validate(data)

    assert record.occurred_at.utcoffset() == timedelta(0)
    assert record.created_at.utcoffset() == timedelta(0)

    assert record.occurred_at.hour == 4
    assert record.occurred_at.minute == 30


def test_created_at_cannot_precede_occurred_at():

    now = datetime.now(timezone.utc)

    data = create_activity_data(
        occurred_at=now,
        created_at=now - timedelta(minutes=5)
    )

    with pytest.raises(
        ValidationError,
        match="created_at cannot be earlier than occurred_at"
    ):
        ActivityLogRecord.model_validate(data)


# --------------------------------------------------
# 7. Immutability
# --------------------------------------------------

def test_activity_record_is_immutable():

    record = ActivityLogRecord.model_validate(
        create_activity_data()
    )

    with pytest.raises(ValidationError):
        record.action = "modified_action"


# --------------------------------------------------
# 8. Unknown field rejection
# --------------------------------------------------

def test_activity_record_rejects_unknown_fields():

    data = create_activity_data(
        unexpected_field="not_allowed"
    )

    with pytest.raises(ValidationError):
        ActivityLogRecord.model_validate(data)


def test_activity_record_nested_changes_are_immutable():

    data = create_activity_data(
        changes={
            "status": {
                "old": "pending",
                "new": "in_progress"
            }
        }
    )

    record = ActivityLogRecord.model_validate(data)

    with pytest.raises((TypeError, ValidationError)):
        record.changes["status"]["new"] = "cancelled"


def test_activity_record_nested_metadata_is_immutable():

    data = create_activity_data(
        metadata={
            "room": {
                "number": "305"
            }
        }
    )

    record = ActivityLogRecord.model_validate(data)

    with pytest.raises((TypeError, ValidationError)):
        record.metadata["room"]["number"] = "410"


def test_activity_record_metadata_lists_are_immutable():

    data = create_activity_data(
        metadata={
            "assigned_staff": [
                "staff_101",
                "staff_102"
            ]
        }
    )

    record = ActivityLogRecord.model_validate(data)

    with pytest.raises(AttributeError):
        record.metadata["assigned_staff"].append("staff_103")