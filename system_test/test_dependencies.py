
import pytest
from unittest.mock import Mock

from fastapi import HTTPException

from api.dependencies import get_authenticated_actor
from agent.session_service import SessionError
from agent.actor_resolution_service import ActorResolutionError


@pytest.fixture
def session_service():
    service = Mock()
    service.validate_session.return_value = Mock(
        user_id="user-123",
        session_id="session-123"
    )
    return service


@pytest.fixture
def actor_resolution_service():
    service = Mock()
    return service


@pytest.fixture
def authenticated_actor_dependencies(
    session_service,
    actor_resolution_service
):
    return {
        "request": Mock(),
        "session_service": session_service,
        "actor_resolution_service": actor_resolution_service
    }


BUSINESS_ID = "business-123"
CLIENT_ID = "client-123"
STAFF_ID = "staff-101"
SESSION_TOKEN = "valid-session-token"


# --------------------------------------------------
# SUCCESS CASES
# --------------------------------------------------

# --------------------------------------------------
# SUCCESS CASES
# --------------------------------------------------

@pytest.mark.parametrize(
    "staff_id",
    [
        "staff-receptionist-101",
        "staff-housekeeping-supervisor-102",
        "staff-housekeeping-attendant-103",
    ],
)
def test_resolves_selected_staff_actor_successfully(
    authenticated_actor_dependencies,
    staff_id,
):
    session_service = authenticated_actor_dependencies["session_service"]
    actor_resolution_service = authenticated_actor_dependencies[
        "actor_resolution_service"
    ]

    expected_actor = Mock()
    actor_resolution_service.resolve_staff_actor.return_value = expected_actor

    result = get_authenticated_actor(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        session_token=SESSION_TOKEN,
        actor_type="staff",
        staff_id=staff_id,
        **authenticated_actor_dependencies
    )

    assert result is expected_actor

    session_service.validate_session.assert_called_once_with(
        SESSION_TOKEN
    )

    actor_resolution_service.resolve_staff_actor.assert_called_once_with(
        authenticated_session=session_service.validate_session.return_value,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=staff_id,
    )

    actor_resolution_service.resolve_tenant_member_actor.assert_not_called()


def test_resolves_tenant_member_actor_successfully(
    authenticated_actor_dependencies
):
    session_service = authenticated_actor_dependencies["session_service"]
    actor_resolution_service = authenticated_actor_dependencies[
        "actor_resolution_service"
    ]

    expected_actor = Mock()
    actor_resolution_service.resolve_tenant_member_actor.return_value = (
        expected_actor
    )

    result = get_authenticated_actor(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        session_token=SESSION_TOKEN,
        actor_type="tenant_member",
        **authenticated_actor_dependencies
    )

    assert result is expected_actor

    session_service.validate_session.assert_called_once_with(
        SESSION_TOKEN
    )

    actor_resolution_service.resolve_tenant_member_actor.assert_called_once_with(
        authenticated_session=session_service.validate_session.return_value,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )

    actor_resolution_service.resolve_staff_actor.assert_not_called()


# --------------------------------------------------
# AUTHENTICATION FAILURE CASES
# --------------------------------------------------

def test_missing_session_cookie_returns_401(
    authenticated_actor_dependencies
):
    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=None,
            actor_type="staff",
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Authentication required."

    authenticated_actor_dependencies[
        "session_service"
    ].validate_session.assert_not_called()


def test_invalid_session_returns_401(
    authenticated_actor_dependencies
):
    session_service = authenticated_actor_dependencies["session_service"]
    session_service.validate_session.side_effect = SessionError()

    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=SESSION_TOKEN,
            actor_type="staff",
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid or expired session."

    authenticated_actor_dependencies[
        "actor_resolution_service"
    ].resolve_staff_actor.assert_not_called()


# --------------------------------------------------
# AUTHORIZATION / ACTOR RESOLUTION FAILURE CASES
# --------------------------------------------------

# def test_missing_staff_association_returns_403(
#     authenticated_actor_dependencies
# ):
#     actor_resolution_service = authenticated_actor_dependencies[
#         "actor_resolution_service"
#     ]

#     actor_resolution_service.resolve_staff_actor.side_effect = (
#         ActorResolutionError()
#     )

#     with pytest.raises(HTTPException) as exc_info:
#         get_authenticated_actor(
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             session_token=SESSION_TOKEN,
#             actor_type="staff",
#             **authenticated_actor_dependencies
#         )

#     assert exc_info.value.status_code == 400
#     assert exc_info.value.detail == (
#         "No active staff association exists for this tenant."
#     )


def test_missing_tenant_membership_returns_403(
    authenticated_actor_dependencies
):
    actor_resolution_service = authenticated_actor_dependencies[
        "actor_resolution_service"
    ]

    actor_resolution_service.resolve_tenant_member_actor.side_effect = (
        ActorResolutionError()
    )

    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=SESSION_TOKEN,
            actor_type="tenant_member",
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == (
        "No active tenant membership exists for this tenant."
    )


# --------------------------------------------------
# INVALID ACTOR TYPE
# --------------------------------------------------

@pytest.mark.parametrize(
    "actor_type",
    [
        None,
        "guest",
        "admin",
        "invalid"
    ]
)
def test_unsupported_actor_type_returns_400(
    authenticated_actor_dependencies,
    actor_type
):
    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=SESSION_TOKEN,
            actor_type=actor_type,
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Unsupported X-Actor-Type."

    authenticated_actor_dependencies[
        "session_service"
    ].validate_session.assert_called_once_with(SESSION_TOKEN)

    authenticated_actor_dependencies[
        "actor_resolution_service"
    ].resolve_staff_actor.assert_not_called()

    authenticated_actor_dependencies[
        "actor_resolution_service"
    ].resolve_tenant_member_actor.assert_not_called()




# --------------------------------------------------
# STAFF ASSOCIATION VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "staff_id",
    [
        None,
        "",
        "   ",
    ],
)
def test_staff_actor_without_valid_staff_id_returns_400(
    authenticated_actor_dependencies,
    staff_id,
):
    session_service = authenticated_actor_dependencies["session_service"]
    actor_resolution_service = authenticated_actor_dependencies[
        "actor_resolution_service"
    ]

    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=SESSION_TOKEN,
            actor_type="staff",
            staff_id=staff_id,
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 400

    session_service.validate_session.assert_called_once_with(
        SESSION_TOKEN
    )

    actor_resolution_service.resolve_staff_actor.assert_not_called()
    actor_resolution_service.resolve_tenant_member_actor.assert_not_called()


# --------------------------------------------------
# AUTHORIZATION FAILURE CASES
# --------------------------------------------------

def test_unauthorized_staff_association_returns_403(
    authenticated_actor_dependencies,
):
    session_service = authenticated_actor_dependencies["session_service"]
    actor_resolution_service = authenticated_actor_dependencies[
        "actor_resolution_service"
    ]

    actor_resolution_service.resolve_staff_actor.side_effect = (
        ActorResolutionError()
    )

    with pytest.raises(HTTPException) as exc_info:
        get_authenticated_actor(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            session_token=SESSION_TOKEN,
            actor_type="staff",
            staff_id=STAFF_ID,
            **authenticated_actor_dependencies
        )

    assert exc_info.value.status_code == 403

    session_service.validate_session.assert_called_once_with(
        SESSION_TOKEN
    )

    actor_resolution_service.resolve_staff_actor.assert_called_once_with(
        authenticated_session=session_service.validate_session.return_value,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=STAFF_ID,
    )

    actor_resolution_service.resolve_tenant_member_actor.assert_not_called()