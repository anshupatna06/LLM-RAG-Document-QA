
import pytest
from uuid import uuid4

from agent.staff import StaffRecord, StaffRole
from agent.staff_repository import InMemoryStaffRepository
from agent.staff_service import StaffService

from agent.departments import DepartmentService
from agent.authorization_service import AuthorizationService, AuthorizationError
from agent.staff_authorization_policy import StaffAuthorizationPolicy

from agent.departments import InMemoryDepartmentRepository
from agent.activity_log_service import ActivityLogService
from agent.actor_context import ActorContext
from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)

from agent.authorization_service import AuthorizationService
from agent.staff_authorization_policy import StaffAuthorizationPolicy
from agent.tenant_membership import TenantMembershipRole
from agent.activity_log_repository import (
    InMemoryActivityLogRepository,
)
from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService
# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def staff_repository():
    return InMemoryStaffRepository()

@pytest.fixture
def activity_log_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_log_repository):
    return ActivityLogService(activity_log_repository)


@pytest.fixture
def department_repository():
    return InMemoryDepartmentRepository()


@pytest.fixture
def department_service(department_repository, activity_log_service):
    return DepartmentService(department_repository, activity_log_service)



@pytest.fixture
def another_tenant_department(department_service, actor_context):
    return department_service.create_department(
        name="Reception",
        code="REC",
        business_id="hotel",
        client_id="taj",
        description="Handles guest reception",
        actor_context=actor_context
    )

@pytest.fixture
def user_repository():
    return InMemoryUserRepository()

@pytest.fixture
def user_service(user_repository):
    return UserService(user_repository)
    
from datetime import datetime, timezone


@pytest.fixture
def active_user(user_service):
    now = datetime.now(timezone.utc)

    return user_service.create_user(
        user_id="user_101",
        email="rahul.user@example.com",
        created_at=now,
        updated_at=now
    )


@pytest.fixture
def authorization_service():
    return AuthorizationService()


@pytest.fixture
def tenant_admin_actor(tenant):
    return ActorContext(
        actor_type=ActivityActorType.TENANT_MEMBER,
        actor_id="membership_101",
        user_id="user_101",
        tenant_membership_id="membership_101",
        tenant_membership_role=TenantMembershipRole.TENANT_ADMIN,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
    )



@pytest.fixture
def service(
    staff_repository,
    department_service,
    activity_log_service,
    user_service,
    authorization_service,
):
    staff_service = StaffService(
        staff_repository,
        department_service,
        activity_log_service,
        user_service,
        authorization_service,
    )

    staff_authorization_policy = StaffAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
    )

    staff_service.staff_authorization_policy = (
        staff_authorization_policy
    )

    return staff_service


@pytest.fixture
def tenant():
    return {
        "business_id": "hotel",
        "client_id": "gardenia"
    }

@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )

@pytest.fixture
def department(department_service, tenant, actor_context):
    return department_service.create_department(
        name="Reception",
        code="REC",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        description="Handles guest reception",
        actor_context=actor_context
    )


@pytest.fixture
def valid_staff_data(department, tenant):
    return {
        "staff_id": "staff_101",
        "business_id": tenant["business_id"],
        "client_id": tenant["client_id"],
        "full_name": "Rahul Sharma",
        "department_id": department.department_id,
        "role": StaffRole.RECEPTIONIST,
        "email": "rahul@example.com",
        "phone": "9876543210",
        "is_active": True
    }


# ==================================================
# CREATE STAFF
# ==================================================

def test_create_staff_successfully(service, valid_staff_data,actor_context):
    result = service.create_staff(**valid_staff_data,actor_context=actor_context)

    assert isinstance(result, StaffRecord)
    assert result.staff_id == "staff_101"
    assert result.full_name == "Rahul Sharma"
    assert result.is_active is True


def test_create_staff_normalizes_email(service, valid_staff_data, actor_context):
    valid_staff_data["email"] = "  RAHUL@Example.COM  "

    result = service.create_staff(**valid_staff_data, actor_context=actor_context)

    assert result.email == "rahul@example.com"


def test_create_staff_rejects_duplicate_staff_id(
    service, valid_staff_data, actor_context
):
    service.create_staff(**valid_staff_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        service.create_staff(**valid_staff_data, actor_context=actor_context)


def test_create_staff_rejects_duplicate_email_within_tenant(
    service, valid_staff_data, actor_context
):
    service.create_staff(**valid_staff_data,actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_102"

    with pytest.raises(ValueError):
        service.create_staff(**second_data, actor_context=actor_context)



def test_create_staff_allows_same_email_across_tenants(
    service,
    valid_staff_data,
    another_tenant_department,
    actor_context
):
    first = service.create_staff(**valid_staff_data, actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second_data["department_id"] = another_tenant_department.department_id

    second = service.create_staff(**second_data, actor_context=actor_context)

    assert first.email == second.email
    assert first.client_id != second.client_id



def test_create_staff_allows_missing_email_and_phone(
    service, valid_staff_data, actor_context
):
    valid_staff_data["email"] = None
    valid_staff_data["phone"] = None

    result = service.create_staff(**valid_staff_data,actor_context=actor_context)

    assert result.email is None
    assert result.phone is None


def test_create_staff_rejects_nonexistent_department(
    service, valid_staff_data, actor_context
):
    valid_staff_data["department_id"] = uuid4()

    with pytest.raises(ValueError):
        service.create_staff(**valid_staff_data, actor_context=actor_context)


def test_create_staff_rejects_inactive_department(
    service,
    department_service,
    department,
    valid_staff_data,
    tenant,
    actor_context
):
    department_service.deactivate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    with pytest.raises(ValueError):
        service.create_staff(**valid_staff_data, actor_context=actor_context)


def test_create_staff_rejects_cross_tenant_department(
    service, valid_staff_data, actor_context
):
    valid_staff_data["client_id"] = "another_client"

    with pytest.raises(ValueError):
        service.create_staff(**valid_staff_data, actor_context=actor_context)


# ==================================================
# GET STAFF
# ==================================================

def test_get_staff_returns_existing_staff(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    result = service.get_staff(
        created.staff_id,
        "hotel",
        "gardenia"
    )

    assert result == created


def test_get_staff_returns_none_for_missing_staff(service):
    result = service.get_staff(
        "unknown_staff",
        "hotel",
        "gardenia"
    )

    assert result is None


def test_get_staff_prevents_cross_tenant_access(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    result = service.get_staff(
        created.staff_id,
        "hotel",
        "another_client"
    )

    assert result is None


# ==================================================
# LIST STAFF
# ==================================================


def test_list_staff_returns_only_tenant_records(
    service,
    valid_staff_data,
    another_tenant_department,
    actor_context
):
    first = service.create_staff(**valid_staff_data, actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second_data["department_id"] = another_tenant_department.department_id

    second = service.create_staff(**second_data, actor_context=actor_context)

    result = service.list_staff("hotel", "gardenia")

    assert first in result
    assert second not in result



def test_list_staff_includes_inactive_by_default(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    result = service.list_staff("hotel", "gardenia")

    assert any(
        staff.staff_id == created.staff_id
        for staff in result
    )


def test_list_staff_can_exclude_inactive(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    result = service.list_staff(
        "hotel",
        "gardenia",
        include_inactive=False
    )

    assert all(
        staff.staff_id != created.staff_id
        for staff in result
    )


# ==================================================
# LIST DEPARTMENT STAFF
# ==================================================


def test_list_department_staff_returns_matching_records(
    service,
    department_service,
    department,
    valid_staff_data,
    tenant,
    actor_context
):
    first = service.create_staff(**valid_staff_data, actor_context=actor_context)

    another_department = department_service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    second_data = valid_staff_data.copy()
    second_data["email"] = "another@example.com"
    second_data["staff_id"] = "staff_102"
    second_data["department_id"] = another_department.department_id

    service.create_staff(**second_data,actor_context=actor_context)

    result = service.list_department_staff(
        department.department_id,
        "hotel",
        "gardenia"
    )

    assert result == [first]



def test_list_department_staff_respects_tenant(
    service,
    valid_staff_data,
    another_tenant_department,
    actor_context
):
    first = service.create_staff(**valid_staff_data,actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second_data["department_id"] = another_tenant_department.department_id

    service.create_staff(**second_data,actor_context=actor_context)

    result = service.list_department_staff(
        first.department_id,
        "hotel",
        "gardenia"
    )

    assert result == [first]



# ==================================================
# UPDATE STAFF
# ==================================================

def test_update_staff_name_and_phone(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data,actor_context=actor_context)

    result = service.update_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        full_name="Rahul Kumar",
        phone="9999999999",
        actor_context=actor_context
    )

    assert result.full_name == "Rahul Kumar"
    assert result.phone == "9999999999"
    assert result.updated_at >= created.updated_at


def test_update_staff_allows_own_existing_email(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    result = service.update_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        full_name="Rahul Kumar",
        email=created.email,
        actor_context=actor_context
    )

    assert result.email == created.email
    assert result.full_name == "Rahul Kumar"


def test_update_staff_rejects_duplicate_email(
    service, valid_staff_data, actor_context
):
    first = service.create_staff(**valid_staff_data, actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_102"
    second_data["email"] = "second@example.com"

    second = service.create_staff(**second_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        service.update_staff(
            second.staff_id,
            "hotel",
            "gardenia",
            email=first.email,
            actor_context=actor_context
        )



def test_update_staff_allows_same_email_in_another_tenant(
    service,
    valid_staff_data,
    another_tenant_department,
    actor_context
):
    first = service.create_staff(**valid_staff_data, actor_context=actor_context)

    second_data = valid_staff_data.copy()
    second_data["staff_id"] = "staff_202"
    second_data["client_id"] = "taj"
    second_data["department_id"] = another_tenant_department.department_id
    second_data["email"] = "other@example.com"

    second = service.create_staff(**second_data, actor_context=actor_context)

    result = service.update_staff(
        second.staff_id,
        "hotel",
        "taj",
        email=first.email,
        actor_context=actor_context
    )

    assert result.email == first.email



def test_update_staff_rejects_invalid_department(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        service.update_staff(
            created.staff_id,
            "hotel",
            "gardenia",
            department_id=uuid4(),
            actor_context=actor_context
        )



def test_update_staff_rejects_inactive_department(
    service,
    department_service,
    valid_staff_data,
    tenant,
    actor_context
):
    created = service.create_staff(**valid_staff_data,actor_context=actor_context)

    another_department = department_service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    department_service.deactivate_department(
        another_department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    with pytest.raises(ValueError):
        service.update_staff(
            created.staff_id,
            "hotel",
            "gardenia",
            department_id=another_department.department_id,
            actor_context=actor_context
        )



def test_update_staff_rejects_missing_staff(service,actor_context):
    with pytest.raises(ValueError):
        service.update_staff(
            "unknown_staff",
            "hotel",
            "gardenia",
            full_name="Updated Name",
            actor_context=actor_context
        )


# ==================================================
# DEACTIVATE STAFF
# ==================================================

def test_deactivate_staff(service, valid_staff_data, actor_context):
    created = service.create_staff(**valid_staff_data,actor_context=actor_context)

    result = service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    assert result.is_active is False


def test_deactivate_staff_is_idempotent(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    first = service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    second = service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    assert first.is_active is False
    assert second.is_active is False


def test_deactivate_staff_prevents_cross_tenant_access(
    service, valid_staff_data, actor_context
):
    service.create_staff(**valid_staff_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        service.deactivate_staff(
            "staff_101",
            "hotel",
            "another_client",
            actor_context=actor_context
        )


def test_deactivate_staff_rejects_missing_staff(service, actor_context):
    with pytest.raises(ValueError):
        service.deactivate_staff(
            "unknown_staff",
            "hotel",
            "gardenia",
            actor_context=actor_context
        )


# ==================================================
# ACTIVATE STAFF
# ==================================================

def test_activate_staff(service, valid_staff_data, actor_context):
    created = service.create_staff(**valid_staff_data, actor_context=actor_context)

    service.deactivate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    result = service.activate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    assert result.is_active is True


def test_activate_staff_is_idempotent(
    service, valid_staff_data, actor_context
):
    created = service.create_staff(**valid_staff_data,actor_context=actor_context)

    result = service.activate_staff(
        created.staff_id,
        "hotel",
        "gardenia",
        actor_context=actor_context
    )

    assert result.is_active is True


def test_activate_staff_prevents_cross_tenant_access(
    service, valid_staff_data, actor_context
):
    service.create_staff(**valid_staff_data, actor_context=actor_context)

    with pytest.raises(ValueError):
        service.activate_staff(
            "staff_101",
            "hotel",
            "another_client",
            actor_context=actor_context
        )


def test_activate_staff_rejects_missing_staff(service, actor_context):
    with pytest.raises(ValueError):
        service.activate_staff(
            "unknown_staff",
            "hotel",
            "gardenia",
            actor_context=actor_context
        )


def test_create_staff_without_linked_user(
    service, valid_staff_data, actor_context
):
    result = service.create_staff(
        **valid_staff_data,
        actor_context=actor_context
    )

    assert result.user_id is None



def test_create_staff_with_existing_active_user(
    service, valid_staff_data, active_user, actor_context
):
    valid_staff_data["user_id"] = active_user.user_id

    result = service.create_staff(
        **valid_staff_data,
        actor_context=actor_context
    )

    assert result.user_id == active_user.user_id



def test_create_staff_rejects_nonexistent_user(
    service, valid_staff_data, actor_context
):
    valid_staff_data["user_id"] = "user_does_not_exist"

    with pytest.raises(ValueError, match="User does not exist"):
        service.create_staff(
            **valid_staff_data,
            actor_context=actor_context
        )




def test_create_staff_rejects_inactive_user(
    service, valid_staff_data, active_user, user_service, actor_context
):
    user_service.deactivate_user(active_user.user_id)

    valid_staff_data["user_id"] = active_user.user_id

    with pytest.raises(ValueError, match="inactive User"):
        service.create_staff(
            **valid_staff_data,
            actor_context=actor_context
        )



def test_same_user_can_have_staff_records_in_different_tenants(
    service,
    valid_staff_data,
    active_user,
    another_tenant_department,
    actor_context
):
    first_data = valid_staff_data.copy()
    first_data["user_id"] = active_user.user_id

    first_staff = service.create_staff(
        **first_data,
        actor_context=actor_context
    )

    second_data = valid_staff_data.copy()
    second_data.update({
        "staff_id": "staff_102",
        "business_id": "hotel",
        "client_id": "taj",
        "department_id": another_tenant_department.department_id,
        "email": "rahul.taj@example.com",
        "user_id": active_user.user_id
    })

    second_staff = service.create_staff(
        **second_data,
        actor_context=actor_context
    )

    assert first_staff.user_id == active_user.user_id
    assert second_staff.user_id == active_user.user_id

    assert first_staff.client_id == "gardenia"
    assert second_staff.client_id == "taj"



def test_create_staff_rejects_duplicate_active_user_association(
    service, valid_staff_data, active_user, actor_context
):
    first_data = valid_staff_data.copy()
    first_data["user_id"] = active_user.user_id

    service.create_staff(
        **first_data,
        actor_context=actor_context
    )

    second_data = valid_staff_data.copy()
    second_data.update({
        "staff_id": "staff_102",
        "email": "rahul.second@example.com",
        "user_id": active_user.user_id
    })

    with pytest.raises(ValueError, match="active Staff record"):
        service.create_staff(
            **second_data,
            actor_context=actor_context
        )