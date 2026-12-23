
import pytest

from agent.departments import (
    DepartmentService,
    InMemoryDepartmentRepository,
)
from unittest.mock import MagicMock

from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.activity_log_repository import (
    InMemoryActivityLogRepository,
)
from agent.activity_log_service import ActivityLogService
from agent.actor_context import ActorContext

@pytest.fixture
def repository():
    return InMemoryDepartmentRepository()



@pytest.fixture
def activity_log_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_log_repository):
    return ActivityLogService(activity_log_repository)

@pytest.fixture
def department_authorization_policy():
    policy =  MagicMock()
    policy.authorize_department_collection.return_value = None
    return policy


@pytest.fixture
def service(repository, activity_log_service, department_authorization_policy):
    return DepartmentService(
        repository,
        activity_log_service,
        department_authorization_policy
    )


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
def department(service, tenant, actor_context):
    return service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        description="Handles room cleaning and maintenance",
        actor_context=actor_context
    )



def test_create_department(service, tenant, actor_context):

    department = service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    assert department.name == "Housekeeping"
    assert department.code == "HK"
    assert department.is_active is True
    assert department.business_id == "hotel"
    assert department.client_id == "gardenia"
    assert department.department_id is not None


def test_create_department_normalizes_code(service, tenant, actor_context):

    department = service.create_department(
        name="Housekeeping",
        code=" hk ",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    assert department.code == "HK"


def test_create_department_rejects_duplicate_code(
    service,
    tenant,
    actor_context
):

    service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    with pytest.raises(ValueError, match="already exists"):
        service.create_department(
            name="Housekeeping Operations",
            code="hk",
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            actor_context=actor_context
        )



def test_create_department_rejects_empty_business_id(service):

    with pytest.raises(ValueError, match="business_id"):
        service.create_department(
            name="Housekeeping",
            code="HK",
            business_id=" ",
            client_id="gardenia",
            actor_context=actor_context
        )


def test_create_department_rejects_empty_client_id(service):

    with pytest.raises(ValueError, match="client_id"):
        service.create_department(
            name="Housekeeping",
            code="HK",
            business_id="hotel",
            client_id=" ",
            actor_context=actor_context
        )


def test_get_department(service, tenant, department, actor_context):

    result = service.get_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    assert result == department


def test_get_department_rejects_wrong_tenant(
    service,
    department,
    actor_context
):

    with pytest.raises(ValueError, match="not found"):
        service.get_department(
            department_id=department.department_id,
            business_id="hotel",
            client_id="another_client",
            actor_context=actor_context
        )


def test_list_departments_is_tenant_scoped(
    service,
    tenant,
    actor_context
):

    service.create_department(
        name="Housekeeping",
        code="HK",
        business_id="hotel",
        client_id="gardenia",
        actor_context=actor_context
    )

    service.create_department(
        name="Reception",
        code="FO",
        business_id="hotel",
        client_id="another_client",
        actor_context=actor_context
    )

    departments = service.list_departments(
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    assert len(departments) == 1
    assert departments[0].code == "HK"



def test_update_department_name(
    service,
    tenant,
    department,
    actor_context
):

    updated = service.update_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        name="Housekeeping Operations",
        actor_context=actor_context
    )

    assert updated.name == "Housekeeping Operations"
    assert updated.code == "HK"
    assert updated.department_id == department.department_id


def test_update_department_description(
    service,
    tenant,
    department,
    actor_context
):

    updated = service.update_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        description="Manages housekeeping operations",
        actor_context=actor_context
    )

    assert updated.description == "Manages housekeeping operations"


def test_clear_department_description(
    service,
    tenant,
    department,
    actor_context
):

    updated = service.update_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        description=None,
        actor_context=actor_context
    )

    assert updated.description is None


def test_update_department_without_changes_fails(
    service,
    tenant,
    department,
    actor_context
):

    with pytest.raises(ValueError, match="No department changes"):
        service.update_department(
            department_id=department.department_id,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            actor_context=actor_context
        )


def test_update_department_rejects_empty_name(
    service,
    tenant,
    department,
    actor_context
):

    with pytest.raises(ValueError):
        service.update_department(
            department_id=department.department_id,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            name=" ",
            actor_context=actor_context
        )



def test_deactivate_department(
    service,
    tenant,
    department,
    actor_context
):

    updated = service.deactivate_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    assert updated.is_active is False


def test_deactivate_department_is_idempotent(
    service,
    tenant,
    department,
    actor_context
):

    first = service.deactivate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    second = service.deactivate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    assert first == second
    assert second.is_active is False


def test_activate_department(
    service,
    tenant,
    department,
    actor_context
):

    service.deactivate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    updated = service.activate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    assert updated.is_active is True


def test_activate_already_active_department(
    service,
    tenant,
    department,
    actor_context
):

    updated = service.activate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    assert updated == department




def test_validate_active_department(
    service,
    tenant,
    department
):

    result = service.validate_active_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"]
    )

    assert result == department
    assert result.is_active is True


def test_validate_inactive_department_fails(
    service,
    tenant,
    department,
    actor_context
):

    service.deactivate_department(
        department.department_id,
        tenant["business_id"],
        tenant["client_id"],
        actor_context=actor_context
    )

    with pytest.raises(ValueError, match="Inactive departments"):
        service.validate_active_department(
            department_id=department.department_id,
            business_id=tenant["business_id"],
            client_id=tenant["client_id"]
        )


def test_create_department_logs_activity(
    service,
    tenant,
    actor_context,
    activity_log_repository
):

    department = service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    logs = activity_log_repository.list_by_tenant(
        tenant["business_id"],
        tenant["client_id"]
    )

    assert len(logs) == 1

    log = logs[0]

    assert log.actor_type == ActivityActorType.SYSTEM
    assert log.actor_id == "system:test"
    assert log.action == "department_created"
    assert log.category == ActivityCategory.DEPARTMENT
    assert log.entity_type == "department"
    assert log.entity_id == str(department.department_id)



def test_create_department_invokes_authorization(
    service, tenant, actor_context
):
    service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_action.assert_called_once()


def test_get_department_invokes_authorization(
    service, department, tenant, actor_context
):

    service.department_authorization_policy \
        .authorize_department_action.reset_mock()
    
    service.get_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_action.assert_called_once()


def test_list_departments_invokes_collection_authorization(
    service, tenant, actor_context
):
    service.list_departments(
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_collection.assert_called_once()


def test_update_department_invokes_authorization(
    service, department, tenant, actor_context
):

    service.department_authorization_policy \
        .authorize_department_action.reset_mock()
    
    service.update_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context,
        description="Updated department description"
    )

    service.department_authorization_policy \
        .authorize_department_action.assert_called_once()


def test_deactivate_department_invokes_authorization(
    service, department, tenant, actor_context
):

    service.department_authorization_policy \
        .authorize_department_action.reset_mock()
    
    service.deactivate_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_action.assert_called_once()


def test_activate_department_invokes_authorization(
    service, department, tenant, actor_context
):

    service.department_authorization_policy \
        .authorize_department_action.reset_mock()

    
    service.deactivate_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_action.reset_mock()

    service.activate_department(
        department_id=department.department_id,
        business_id=tenant["business_id"],
        client_id=tenant["client_id"],
        actor_context=actor_context
    )

    service.department_authorization_policy \
        .authorize_department_action.assert_called_once()




def test_create_department_stops_when_authorization_fails(
    service, repository, tenant, actor_context
):
    service.department_authorization_policy \
        .authorize_department_action.side_effect = PermissionError(
            "Permission denied"
        )

    with pytest.raises(PermissionError):
        service.create_department(
            name="Housekeeping",
            code="HK",
            business_id=tenant["business_id"],
            client_id=tenant["client_id"],
            actor_context=actor_context
        )

    departments = repository.list_by_tenant(
        tenant["business_id"],
        tenant["client_id"]
    )

    assert len(departments) == 0
