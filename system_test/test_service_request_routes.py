from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agent.activity_logs import ActivityActorType
from agent.actor_context import ActorContext
from agent.actor_resolution_service import ActorResolutionError
from agent.authorization_service import AuthorizationError
from agent.service_requests import (
    PrioritySource,
    RequestActorType,
    RequestPriority,
    ServiceRequestRecord,
    ServiceRequestStatus,
)
from agent.staff import StaffRole
from api.dependencies import get_authenticated_actor
from api.service_request_routes import (
    get_actor_resolution_service,
    get_service_request_service,
    service_request_router,
)


BUSINESS_ID = "business-123"
CLIENT_ID = "client-456"
OTHER_BUSINESS_ID = "business-other"
OTHER_CLIENT_ID = "client-other"
REQUEST_ID = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
ROOM_ID = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
LOCATION_ID = UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")


def make_guest_actor():
    return ActorContext(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest-session-001",
        guest_session_id="guest-session-001",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_staff_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff-001",
        user_id="user-001",
        staff_id="staff-001",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )


def make_record(
    *,
    request_id=REQUEST_ID,
    status=ServiceRequestStatus.PENDING,
    room_id=ROOM_ID,
    location_id=None,
    created_by_type=RequestActorType.GUEST,
    created_by_id="guest-session-001",
):
    now = datetime.now(timezone.utc)
    return ServiceRequestRecord(
        request_id=request_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        room_id=room_id,
        location_id=location_id,
        location_details=None,
        category="housekeeping",
        request_type="Extra towels",
        description="Please send two extra towels",
        quantity=2,
        unit="pieces",
        display_text="2 extra towels",
        priority=RequestPriority.NORMAL,
        priority_source=PrioritySource.SYSTEM,
        status=status,
        created_by_type=created_by_type,
        created_by_id=created_by_id,
        created_at=now,
        updated_at=now,
    )


def request_url(path=""):
    return f"/{BUSINESS_ID}/{CLIENT_ID}/service-requests{path}"


def create_payload(**overrides):
    payload = {
        "room_number": "305",
        "request_type": "Extra towels",
        "quantity": 2,
        "unit": "pieces",
        "display_text": "2 extra towels",
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def guest_actor():
    return make_guest_actor()


@pytest.fixture
def staff_actor():
    return make_staff_actor()


@pytest.fixture
def service_request_service():
    return MagicMock()


@pytest.fixture
def actor_resolution_service(guest_actor):
    resolver = MagicMock()
    resolver.resolve_guest_actor.return_value = guest_actor
    return resolver


@pytest.fixture
def app(service_request_service, actor_resolution_service, staff_actor):
    application = FastAPI()
    application.include_router(service_request_router)
    application.state.service_request_service = service_request_service
    application.state.actor_resolution_service = actor_resolution_service
    application.dependency_overrides[get_authenticated_actor] = lambda: staff_actor
    return application


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Guest request creation
# ---------------------------------------------------------------------------


def test_create_guest_room_request_returns_201_and_uses_resolved_actor(
    client, app, service_request_service, actor_resolution_service, guest_actor
):
    record = make_record()
    service_request_service.create_domain_request.return_value = record

    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=create_payload(),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["request"]["request_id"] == str(REQUEST_ID)
    assert body["request"]["room_id"] == str(ROOM_ID)

    actor_resolution_service.resolve_guest_actor.assert_called_once_with(
        "valid-guest-token"
    )
    kwargs = service_request_service.create_domain_request.call_args.kwargs
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["room_number"] == "305"
    assert kwargs["location_id"] is None
    assert kwargs["actor_context"] is guest_actor


def test_create_guest_location_request_passes_location_id(
    client, service_request_service
):
    location_record = make_record(
        room_id=None,
        location_id=LOCATION_ID,
    )
    service_request_service.create_domain_request.return_value = location_record

    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=create_payload(room_number=None, location_id=str(LOCATION_ID)),
    )

    assert response.status_code == 201
    kwargs = service_request_service.create_domain_request.call_args.kwargs
    assert kwargs["room_number"] is None
    assert kwargs["location_id"] == LOCATION_ID


def test_create_request_requires_guest_session_token(
    client, service_request_service
):
    response = client.post(request_url(), json=create_payload())
    assert response.status_code == 401
    service_request_service.create_domain_request.assert_not_called()


def test_create_request_rejects_invalid_guest_session(
    app, service_request_service, actor_resolution_service
):
    actor_resolution_service.resolve_guest_actor.side_effect = ActorResolutionError()
    with TestClient(app) as test_client:
        response = test_client.post(
            request_url(),
            headers={"X-Guest-Session-Token": "expired-token"},
            json=create_payload(),
        )
    assert response.status_code == 401
    service_request_service.create_domain_request.assert_not_called()


def test_create_request_rejects_guest_actor_from_another_tenant(
    app, service_request_service, actor_resolution_service
):
    actor_resolution_service.resolve_guest_actor.return_value = ActorContext(
        actor_type=ActivityActorType.GUEST,
        actor_id="guest-session-001",
        guest_session_id="guest-session-001",
        business_id=OTHER_BUSINESS_ID,
        client_id=OTHER_CLIENT_ID,
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            request_url(),
            headers={"X-Guest-Session-Token": "valid-guest-token"},
            json=create_payload(),
        )
    assert response.status_code == 403
    service_request_service.create_domain_request.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"request_type": "Extra towels"},
        {
            "room_number": "305",
            "location_id": str(LOCATION_ID),
            "request_type": "Extra towels",
        },
    ],
)
def test_create_request_rejects_missing_or_multiple_targets(
    client, service_request_service, payload
):
    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=payload,
    )
    assert response.status_code == 422
    service_request_service.create_domain_request.assert_not_called()


def test_create_request_rejects_client_supplied_identity_fields(
    client, service_request_service
):
    payload = create_payload(
        created_by_id="attacker",
        created_by_type="staff",
        business_id="attacker-business",
        client_id="attacker-client",
    )
    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=payload,
    )
    assert response.status_code == 422
    service_request_service.create_domain_request.assert_not_called()


@pytest.mark.parametrize(
    "message,expected_status",
    [
        ("Room 305 does not exist for this client", 404),
        (f"Location {LOCATION_ID} does not exist for this client", 404),
        (f"Location {LOCATION_ID} is inactive", 422),
        ("Parent service request does not exist for this client", 404),
        ("Duplicate request ID", 409),
    ],
)
def test_create_request_maps_known_domain_errors(
    client, service_request_service, message, expected_status
):
    service_request_service.create_domain_request.side_effect = ValueError(message)
    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=create_payload(),
    )
    assert response.status_code == expected_status
    assert response.json()["detail"] == message


def test_create_request_maps_authorization_error_to_403(
    client, service_request_service
):
    service_request_service.create_domain_request.side_effect = AuthorizationError()
    response = client.post(
        request_url(),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
        json=create_payload(),
    )
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Listing boundaries
# ---------------------------------------------------------------------------


def test_staff_can_list_tenant_requests(
    client, service_request_service, staff_actor
):
    service_request_service.list_domain_requests.return_value = [
        {
            "request_id": str(REQUEST_ID),
            "room": "305",
            "location": None,
            "request": "Extra towels",
            "business_id": BUSINESS_ID,
            "client_id": CLIENT_ID,
            "quantity": 2,
            "unit": "pieces",
            "display_text": "2 extra towels",
            "status": "pending",
            "time": "09:30 AM",
        }
    ]
    response = client.get(request_url())
    assert response.status_code == 200
    assert response.json()["count"] == 1
    service_request_service.list_domain_requests.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=staff_actor,
    )


def test_guest_can_list_only_through_mine_route(
    client, service_request_service, guest_actor
):
    service_request_service.list_domain_requests.return_value = []
    response = client.get(
        request_url("/mine"),
        headers={"X-Guest-Session-Token": "valid-guest-token"},
    )
    assert response.status_code == 200
    assert response.json() == {"success": True, "count": 0, "requests": []}
    service_request_service.list_domain_requests.assert_called_once_with(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=guest_actor,
    )


def test_tenant_wide_listing_uses_authenticated_actor_not_guest_header(
    app, service_request_service, actor_resolution_service
):
    # Even if a valid guest token is supplied, the collection route uses the
    # authenticated User actor dependency, not the Guest resolver.
    with TestClient(app) as test_client:
        response = test_client.get(
            request_url(),
            headers={"X-Guest-Session-Token": "valid-guest-token"},
        )
    assert response.status_code == 200  # authenticated dependency is overridden as Staff
    actor_resolution_service.resolve_guest_actor.assert_not_called()
    kwargs = service_request_service.list_domain_requests.call_args.kwargs
    assert kwargs["actor_context"].actor_type == ActivityActorType.STAFF


def test_guest_mine_route_rejects_missing_token(client, service_request_service):
    response = client.get(request_url("/mine"))
    assert response.status_code == 401
    service_request_service.list_domain_requests.assert_not_called()


def test_listing_authorization_error_maps_to_403(client, service_request_service):
    service_request_service.list_domain_requests.side_effect = AuthorizationError()
    response = client.get(request_url())
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Lifecycle action routing and request schemas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix,method,expected_kwargs,payload",
    [
        (
            f"/{REQUEST_ID}/start",
            "update_domain_status",
            {"new_status": ServiceRequestStatus.IN_PROGRESS},
            None,
        ),
        (
            f"/{REQUEST_ID}/submit-for-verification",
            "submit_for_verification",
            {},
            None,
        ),
        (
            f"/{REQUEST_ID}/verify",
            "verify_request",
            {"verification_note": None},
            None,
        ),
        (
            f"/{REQUEST_ID}/verify",
            "verify_request",
            {"verification_note": "Checked and approved"},
            {"verification_note": " Checked and approved "},
        ),
        (
            f"/{REQUEST_ID}/reject-verification",
            "reject_verification",
            {"rework_reason": "Please clean the area again"},
            {"rework_reason": " Please clean the area again "},
        ),
        (
            f"/{REQUEST_ID}/cancel",
            "cancel_domain_request",
            {"cancellation_reason": "Guest no longer needs it"},
            {"cancellation_reason": " Guest no longer needs it "},
        ),
    ],
)
def test_lifecycle_routes_call_expected_service_methods(
    client,
    service_request_service,
    staff_actor,
    suffix,
    method,
    expected_kwargs,
    payload,
):
    service_request_service.update_domain_status.return_value = {
        "success": True,
        "request": {
            "request_id": str(REQUEST_ID),
            "room": "305",
            "location": None,
            "request": "Extra towels",
            "business_id": BUSINESS_ID,
            "client_id": CLIENT_ID,
            "quantity": 2,
            "unit": "pieces",
            "display_text": "2 extra towels",
            "status": "in_progress",
            "time": "09:30 AM",
        },
    }
    getattr(service_request_service, method).return_value = {
        "success": True,
        "request": {
            "request_id": str(REQUEST_ID),
            "room": "305",
            "location": None,
            "request": "Extra towels",
            "business_id": BUSINESS_ID,
            "client_id": CLIENT_ID,
            "quantity": 2,
            "unit": "pieces",
            "display_text": "2 extra towels",
            "status": "in_progress",
            "time": "09:30 AM",
        },
    }

    response = (
        client.post(request_url(suffix), json=payload)
        if payload is not None
        else client.post(request_url(suffix))
    )

    assert response.status_code == 200
    kwargs = getattr(service_request_service, method).call_args.kwargs
    assert kwargs["request_id"] == REQUEST_ID
    assert kwargs["business_id"] == BUSINESS_ID
    assert kwargs["client_id"] == CLIENT_ID
    assert kwargs["actor_context"] is staff_actor
    for key, value in expected_kwargs.items():
        assert kwargs[key] == value


@pytest.mark.parametrize(
    "suffix,method,payload",
    [
        (f"/{REQUEST_ID}/start", "update_domain_status", None),
        (f"/{REQUEST_ID}/submit-for-verification", "submit_for_verification", None),
        (f"/{REQUEST_ID}/verify", "verify_request", None),
        (f"/{REQUEST_ID}/reject-verification", "reject_verification", {"rework_reason": "Retry"}),
        (f"/{REQUEST_ID}/cancel", "cancel_domain_request", {"cancellation_reason": "No longer needed"}),
    ],
)
def test_lifecycle_routes_map_authorization_error_to_403(
    client, service_request_service, suffix, method, payload
):
    getattr(service_request_service, method).side_effect = AuthorizationError()
    response = (
        client.post(request_url(suffix), json=payload)
        if payload is not None
        else client.post(request_url(suffix))
    )
    assert response.status_code == 403


def test_reject_verification_requires_nonempty_reason(client, service_request_service):
    response = client.post(
        request_url(f"/{REQUEST_ID}/reject-verification"),
        json={"rework_reason": "   "},
    )
    assert response.status_code == 422
    service_request_service.reject_verification.assert_not_called()


def test_cancel_requires_nonempty_reason(client, service_request_service):
    response = client.post(
        request_url(f"/{REQUEST_ID}/cancel"),
        json={"cancellation_reason": "   "},
    )
    assert response.status_code == 422
    service_request_service.cancel_domain_request.assert_not_called()


def test_verification_note_rejects_blank_value(client, service_request_service):
    response = client.post(
        request_url(f"/{REQUEST_ID}/verify"),
        json={"verification_note": "   "},
    )
    assert response.status_code == 422
    service_request_service.verify_request.assert_not_called()


def test_reject_verification_rejects_unexpected_fields(client, service_request_service):
    response = client.post(
        request_url(f"/{REQUEST_ID}/reject-verification"),
        json={"rework_reason": "Retry", "status": "resolved"},
    )
    assert response.status_code == 422
    service_request_service.reject_verification.assert_not_called()


def test_invalid_request_uuid_is_rejected_before_service_call(
    client, service_request_service
):
    response = client.post(request_url("/not-a-uuid/start"))
    assert response.status_code == 422
    service_request_service.update_domain_status.assert_not_called()


@pytest.mark.parametrize(
    "reason,expected_status",
    [
        ("request_not_found", 404),
        ("invalid_transition", 409),
        ("invalid_status", 422),
        ("invalid_verification_note", 422),
        ("rework_reason_required", 422),
        ("invalid_cancellation_reason", 422),
    ],
)
def test_lifecycle_routes_translate_service_failure_results(
    client, service_request_service, reason, expected_status
):
    service_request_service.update_domain_status.return_value = {
        "success": False,
        "reason": reason,
    }
    response = client.post(request_url(f"/{REQUEST_ID}/start"))
    assert response.status_code == expected_status


# ---------------------------------------------------------------------------
# Authentication and route surface
# ---------------------------------------------------------------------------


def test_staff_route_does_not_call_service_when_authentication_fails(
    app, service_request_service
):
    def reject_authentication():
        raise HTTPException(status_code=401, detail="Authentication required.")

    app.dependency_overrides[get_authenticated_actor] = reject_authentication
    with TestClient(app) as test_client:
        response = test_client.get(request_url())
    assert response.status_code == 401
    service_request_service.list_domain_requests.assert_not_called()


def test_guest_route_does_not_accept_client_supplied_actor_context(
    client, service_request_service
):
    response = client.post(
        request_url(),
        headers={
            "X-Guest-Session-Token": "valid-guest-token",
            "X-Actor-Type": "staff",
        },
        json=create_payload(actor_context={"actor_type": "staff"}),
    )
    assert response.status_code == 422
    service_request_service.create_domain_request.assert_not_called()


def test_service_request_detail_read_route_is_not_exposed(
    client, service_request_service
):
    response = client.get(request_url(f"/{REQUEST_ID}"))
    assert response.status_code == 405 or response.status_code == 404
    service_request_service.get_request.assert_not_called()


def test_unexpected_value_error_is_not_mapped_to_client_error(
    app, service_request_service
):
    service_request_service.list_domain_requests.side_effect = ValueError(
        "Unexpected internal failure"
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get(request_url())
    assert response.status_code == 500
