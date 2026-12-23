
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.security.authentication_service import (
    AuthenticationError,
    AuthenticationResult,
)
from agent.session_service import (
    AuthenticatedSession,
    SessionError,
)
from api.auth_routes import router
from types import SimpleNamespace

from agent.staff import StaffRole
from agent.tenant_membership import TenantMembershipRole


class FakeAuthenticationService:

    GENERIC_ERROR_MESSAGE = "Invalid email or password."

    def __init__(self):
        self.should_fail = False

    def authenticate(self, email, password):

        if self.should_fail:
            raise AuthenticationError(
                self.GENERIC_ERROR_MESSAGE
            )

        return AuthenticationResult(
            user_id="user-101",
            email=email.strip().lower(),
            session_id="session-101",
            session_token="raw-session-token",
            expires_at=(
                datetime.now(timezone.utc)
                + timedelta(days=7)
            ),
        )


class FakeSessionService:

    def __init__(self):
        self.revoked_tokens = []
        self.revoked_user_ids = []
        self.should_fail_validation = False

    def revoke_session(self, token):
        self.revoked_tokens.append(token)

    def validate_session(self, token):

        if self.should_fail_validation:
            raise SessionError()

        return AuthenticatedSession(
            session_id="session-101",
            user_id="user-101",
        )

    def revoke_all_for_user(self, user_id):
        self.revoked_user_ids.append(user_id)



class FakeStaffService:

    def __init__(self):
        self.associations = []
        self.requested_user_ids = []

    def list_active_staff_by_user(self, user_id):

        self.requested_user_ids.append(user_id)

        return self.associations


class FakeTenantMembershipService:

    def __init__(self):
        self.associations = []
        self.requested_user_ids = []

    def list_active_user_memberships(self, user_id):

        self.requested_user_ids.append(user_id)

        return self.associations

    


def create_test_client():

    app = FastAPI()
    app.include_router(router)

    app.state.authentication_service = (
        FakeAuthenticationService()
    )

    app.state.session_service = FakeSessionService()

    app.state.staff_service = FakeStaffService()

    app.state.tenant_membership_service = (
        FakeTenantMembershipService()
    )

    return TestClient(app), app


def test_login_success_sets_httponly_cookie(monkeypatch):

    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")

    client, app = create_test_client()

    response = client.post(
        "/auth/login",
        json={
            "email": " USER@example.com ",
            "password": "correct-password",
        },
    )

    assert response.status_code == 200

    assert response.json()["user_id"] == "user-101"
    assert response.json()["email"] == "user@example.com"

    # The raw token must not appear in JSON.
    assert "raw-session-token" not in response.text

    cookie_header = response.headers["set-cookie"].lower()

    assert "session_token=" in cookie_header
    assert "httponly" in cookie_header
    assert "samesite=lax" in cookie_header


def test_login_failure_returns_generic_401(monkeypatch):

    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")

    client, app = create_test_client()

    app.state.authentication_service.should_fail = True

    response = client.post(
        "/auth/login",
        json={
            "email": "user@example.com",
            "password": "incorrect-password",
        },
    )

    assert response.status_code == 401

    assert response.json()["detail"] == (
        "Invalid email or password."
    )


def test_logout_revokes_current_session(monkeypatch):

    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "existing-session-token",
    )

    response = client.post("/auth/logout")

    assert response.status_code == 204

    assert app.state.session_service.revoked_tokens == [
        "existing-session-token"
    ]

    assert "max-age=0" in response.headers["set-cookie"].lower()


def test_logout_all_revokes_every_user_session(monkeypatch):

    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "existing-session-token",
    )

    response = client.post("/auth/logout-all")

    assert response.status_code == 204

    assert app.state.session_service.revoked_user_ids == [
        "user-101"
    ]


def test_logout_all_requires_valid_session(monkeypatch):

    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")

    client, app = create_test_client()

    app.state.session_service.should_fail_validation = True

    client.cookies.set(
        "session_token",
        "invalid-session-token",
    )

    response = client.post("/auth/logout-all")

    assert response.status_code == 401

    assert app.state.session_service.revoked_user_ids == []


def make_staff_association():

    return SimpleNamespace(
        staff_id="staff-101",
        business_id="hotel",
        client_id="taj",
        role=next(iter(StaffRole)),
    )


def make_membership_association():

    return SimpleNamespace(
        membership_id="membership-101",
        business_id="hotel",
        client_id="taj",
        role=next(iter(TenantMembershipRole)),
    )




def test_get_current_user_associations_returns_both_actor_types():

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "valid-session-token",
    )

    app.state.staff_service.associations = [
        make_staff_association()
    ]

    app.state.tenant_membership_service.associations = [
        make_membership_association()
    ]

    response = client.get("/auth/me/associations")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "user-101"
    assert len(data["associations"]) == 2

    associations = {
        association["actor_type"]: association
        for association in data["associations"]
    }

    assert "staff" in associations
    assert "tenant_member" in associations

    staff = associations["staff"]

    assert staff["actor_id"] == "staff-101"
    assert staff["business_id"] == "hotel"
    assert staff["client_id"] == "taj"
    assert staff["role"] == next(iter(StaffRole)).value

    membership = associations["tenant_member"]

    assert membership["actor_id"] == "membership-101"
    assert membership["business_id"] == "hotel"
    assert membership["client_id"] == "taj"
    assert membership["role"] == next(iter(TenantMembershipRole)).value

    # Both services must receive the authenticated user's ID.
    assert app.state.staff_service.requested_user_ids == [
        "user-101"
    ]

    assert app.state.tenant_membership_service.requested_user_ids == [
        "user-101"
    ]




def test_get_current_user_associations_returns_only_staff():

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "valid-session-token",
    )

    app.state.staff_service.associations = [
        make_staff_association()
    ]

    response = client.get("/auth/me/associations")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "user-101"
    assert len(data["associations"]) == 1

    assert data["associations"][0]["actor_type"] == "staff"




def test_get_current_user_associations_returns_only_membership():

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "valid-session-token",
    )

    app.state.tenant_membership_service.associations = [
        make_membership_association()
    ]

    response = client.get("/auth/me/associations")

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "user-101"
    assert len(data["associations"]) == 1

    assert data["associations"][0]["actor_type"] == "tenant_member"




def test_get_current_user_associations_returns_empty_list():

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "valid-session-token",
    )

    response = client.get("/auth/me/associations")

    assert response.status_code == 200

    assert response.json() == {
        "user_id": "user-101",
        "associations": [],
    }



def test_get_current_user_associations_without_cookie_returns_401():

    client, app = create_test_client()

    response = client.get("/auth/me/associations")

    assert response.status_code == 401

    assert response.json()["detail"] == SessionError.PUBLIC_MESSAGE

    # Services must not be called without authentication.
    assert app.state.staff_service.requested_user_ids == []
    assert app.state.tenant_membership_service.requested_user_ids == []



def test_get_current_user_associations_with_invalid_session_returns_401():

    client, app = create_test_client()

    client.cookies.set(
        "session_token",
        "invalid-session-token",
    )

    app.state.session_service.should_fail_validation = True

    response = client.get("/auth/me/associations")

    assert response.status_code == 401

    assert response.json()["detail"] == SessionError.PUBLIC_MESSAGE

    assert app.state.staff_service.requested_user_ids == []
    assert app.state.tenant_membership_service.requested_user_ids == []