
import pytest
from pydantic import ValidationError

from agent.actor_context import ActorContext
from agent.activity_logs import ActivityActorType
from agent.staff import StaffRole

# --------------------------------------------------
# Valid actor contexts
# --------------------------------------------------

def test_valid_staff_actor_context():

    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_101",
        staff_id="staff_101",
        user_id="user_501",
        business_id="hotel",
        client_id="taj",
        staff_role=StaffRole.RECEPTIONIST,
    )

    assert actor.actor_type == ActivityActorType.STAFF
    assert actor.actor_id == "staff_101"
    assert actor.staff_id == "staff_101"
    assert actor.user_id == "user_501"
    assert actor.staff_role == StaffRole.RECEPTIONIST
    assert actor.business_id == "hotel"
    assert actor.client_id == "taj"


def test_valid_guest_actor_context():

    actor = ActorContext(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest_session_101",
        guest_session_id="guest_session_101"
    )

    assert actor.actor_type == ActivityActorType.GUEST
    assert actor.actor_id == "guest_session_101"
    assert actor.guest_session_id == "guest_session_101"


def test_valid_platform_admin_actor_context():

    actor = ActorContext(
        actor_type=ActivityActorType.PLATFORM_ADMIN,
        actor_id="admin_101",
        platform_admin_id="admin_101"
    )

    assert actor.actor_type == ActivityActorType.PLATFORM_ADMIN
    assert actor.actor_id == "admin_101"
    assert actor.platform_admin_id == "admin_101"


def test_valid_system_actor_context():

    actor = ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:task_scheduler"
    )

    assert actor.actor_type == ActivityActorType.SYSTEM
    assert actor.actor_id == "system:task_scheduler"


# --------------------------------------------------
# Missing actor-specific identity
# --------------------------------------------------

@pytest.mark.parametrize(
    "actor_type, actor_id",
    [
        (ActivityActorType.STAFF, "staff_101"),
        (ActivityActorType.GUEST, "guest_101"),
        (ActivityActorType.PLATFORM_ADMIN, "admin_101"),
    ]
)
def test_human_actor_requires_specific_identity(
    actor_type,
    actor_id
):

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=actor_type,
            actor_id=actor_id
        )


# --------------------------------------------------
# Actor ID consistency
# --------------------------------------------------

@pytest.mark.parametrize(
    "actor_type, actor_id, identity_field",
    [
        (
            ActivityActorType.STAFF,
            "staff_101",
            {"staff_id": "staff_202"}
        ),
        (
            ActivityActorType.GUEST,
            "guest_101",
            {"guest_session_id": "guest_202"}
        ),
        (
            ActivityActorType.PLATFORM_ADMIN,
            "admin_101",
            {"platform_admin_id": "admin_202"}
        ),
    ]
)
def test_actor_id_must_match_specific_identity(
    actor_type,
    actor_id,
    identity_field
):

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=actor_type,
            actor_id=actor_id,
            **identity_field
        )


# --------------------------------------------------
# Conflicting actor identities
# --------------------------------------------------

def test_staff_actor_rejects_guest_identity():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.STAFF,
            actor_id="staff_101",
            staff_id="staff_101",
            guest_session_id="guest_101"
        )


def test_guest_actor_rejects_staff_identity():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.GUEST,
            actor_id="guest_101",
            guest_session_id="guest_101",
            staff_id="staff_101"
        )


def test_platform_admin_rejects_staff_identity():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.PLATFORM_ADMIN,
            actor_id="admin_101",
            platform_admin_id="admin_101",
            staff_id="staff_101"
        )


def test_system_actor_rejects_human_identity():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:scheduler",
            staff_id="staff_101"
        )


# --------------------------------------------------
# String validation
# --------------------------------------------------

def test_actor_id_cannot_be_empty():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="   "
        )


def test_optional_identity_cannot_be_empty():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:scheduler",
            user_id="   "
        )


def test_actor_strings_are_normalized():

    actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id=" staff_101 ",
        staff_id=" staff_101 ",
        user_id=" user_501 ",
        business_id=" hotel ",
        client_id=" taj ",
        staff_role=StaffRole.RECEPTIONIST,
    
    )

    assert actor.actor_id == "staff_101"
    assert actor.staff_id == "staff_101"


# --------------------------------------------------
# Immutability
# --------------------------------------------------

def test_actor_context_is_immutable():

    actor = ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:scheduler"
    )

    with pytest.raises(ValidationError):
        actor.actor_id = "system:modified"


# --------------------------------------------------
# Extra fields
# --------------------------------------------------

def test_actor_context_rejects_unexpected_fields():

    with pytest.raises(ValidationError):
        ActorContext(
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:scheduler",
            unexpected_field="value"
        )
