from datetime import datetime, timezone, timedelta
from uuid import uuid4
from unittest.mock import Mock
import pytest
from pydantic import ValidationError
from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService

from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.work_assignments import WorkAssignmentRecord
from agent.staff_repository import InMemoryStaffRepository
from agent.departments import DepartmentService, InMemoryDepartmentRepository
from agent.staff_service import StaffService
from agent.staff import StaffRole
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.authorization_service import AuthorizationError

from agent.actor_context import ActorContext
from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.activity_log_repository import (
    InMemoryActivityLogRepository,
)
from agent.activity_log_service import ActivityLogService


@pytest.fixture
def valid_assignment_data():
    now = datetime.now(timezone.utc)

    return {
        "business_id": "hotel",
        "client_id": "gardenia",
        "task_id": uuid4(),
        "staff_id": "staff_101",
        "is_lead": False,
        "assigned_by_id": "manager_101",
        "assigned_at": now,
        "created_at": now,
        "updated_at": now,
    }


def test_create_valid_work_assignment(valid_assignment_data):
    assignment = WorkAssignmentRecord(**valid_assignment_data)

    assert assignment.business_id == "hotel"
    assert assignment.client_id == "gardenia"
    assert assignment.staff_id == "staff_101"
    assert assignment.is_lead is False
    assert assignment.removed_at is None
    assert assignment.assignment_id is not None



def test_work_assignment_default_values(valid_assignment_data):
    assignment = WorkAssignmentRecord(
        business_id=valid_assignment_data["business_id"],
        client_id=valid_assignment_data["client_id"],
        task_id=valid_assignment_data["task_id"],
        staff_id=valid_assignment_data["staff_id"],
        assigned_by_id=valid_assignment_data["assigned_by_id"],
    )

    assert assignment.assignment_id is not None
    assert assignment.is_lead is False
    assert assignment.removed_at is None
    assert assignment.assigned_at.tzinfo is not None
    assert assignment.created_at.tzinfo is not None
    assert assignment.updated_at.tzinfo is not None


@pytest.mark.parametrize(
    "field",
    [
        "business_id",
        "client_id",
        "task_id",
        "staff_id",
        "assigned_by_id",
    ],
)
def test_work_assignment_required_fields(
    valid_assignment_data,
    field,
):
    data = valid_assignment_data.copy()
    data.pop(field)

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)


@pytest.mark.parametrize(
    "field",
    [
        "business_id",
        "client_id",
        "staff_id",
        "assigned_by_id",
    ],
)
@pytest.mark.parametrize("value", ["", "   "])
def test_work_assignment_rejects_empty_identifiers(
    valid_assignment_data,
    field,
    value,
):
    data = valid_assignment_data.copy()
    data[field] = value

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)

def test_work_assignment_rejects_invalid_task_id(
    valid_assignment_data,
):
    data = valid_assignment_data.copy()
    data["task_id"] = "invalid-task-id"

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)


@pytest.mark.parametrize(
    "field",
    [
        "assigned_at",
        "created_at",
        "updated_at",
        "removed_at",
    ],
)
def test_work_assignment_rejects_naive_timestamps(
    valid_assignment_data,
    field,
):
    data = valid_assignment_data.copy()
    data["removed_at"] = datetime.now(timezone.utc)
    data[field] = datetime.now()

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)

def test_assignment_cannot_precede_creation(
    valid_assignment_data,
):
    now = datetime.now(timezone.utc)

    data = valid_assignment_data.copy()
    data["created_at"] = now
    data["assigned_at"] = now - timedelta(minutes=5)
    data["updated_at"] = now

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)



def test_update_cannot_precede_creation(
    valid_assignment_data,
):
    now = datetime.now(timezone.utc)

    data = valid_assignment_data.copy()
    data["created_at"] = now
    data["assigned_at"] = now
    data["updated_at"] = now - timedelta(minutes=5)

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)


def test_removal_cannot_precede_assignment(
    valid_assignment_data,
):
    now = datetime.now(timezone.utc)

    data = valid_assignment_data.copy()
    data["assigned_at"] = now
    data["removed_at"] = now - timedelta(minutes=5)
    data["updated_at"] = now

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)


def test_removal_cannot_exceed_updated_at(
    valid_assignment_data,
):
    now = datetime.now(timezone.utc)

    data = valid_assignment_data.copy()
    data["assigned_at"] = now
    data["created_at"] = now
    data["updated_at"] = now
    data["removed_at"] = now + timedelta(minutes=5)

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)


def test_create_removed_work_assignment(valid_assignment_data):
    now = datetime.now(timezone.utc)

    data = valid_assignment_data.copy()
    data["removed_at"] = now + timedelta(minutes=5)
    data["updated_at"] = now + timedelta(minutes=5)

    assignment = WorkAssignmentRecord(**data)

    assert assignment.removed_at == data["removed_at"]


def test_work_assignment_is_immutable(valid_assignment_data):
    assignment = WorkAssignmentRecord(**valid_assignment_data)

    with pytest.raises(ValidationError):
        assignment.is_lead = True


def test_work_assignment_rejects_extra_fields(
    valid_assignment_data,
):
    data = valid_assignment_data.copy()
    data["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        WorkAssignmentRecord(**data)





from uuid import uuid4

import pytest

from agent.work_assignments import WorkAssignmentRecord
from agent.work_assignment_repository import (
    InMemoryWorkAssignmentRepository,
)


BUSINESS_ID = "hotel"
CLIENT_ID = "gardenia"


@pytest.fixture
def repository():
    return InMemoryWorkAssignmentRepository()


@pytest.fixture
def assignment():
    return WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )


def test_get_by_id_returns_assignment_with_correct_tenant(
    repository,
    assignment,
):
    repository.add(assignment)

    result = repository.get_by_id(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == assignment


def test_get_by_id_returns_none_for_unknown_assignment_id(
    repository,
    assignment,
):
    repository.add(assignment)

    result = repository.get_by_id(
        assignment_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result is None


def test_get_by_id_returns_none_for_incorrect_business_id(
    repository,
    assignment,
):
    repository.add(assignment)

    result = repository.get_by_id(
        assignment_id=assignment.assignment_id,
        business_id="clinic",
        client_id=CLIENT_ID,
    )

    assert result is None


def test_get_by_id_returns_none_for_incorrect_client_id(
    repository,
    assignment,
):
    repository.add(assignment)

    result = repository.get_by_id(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id="another_hotel",
    )

    assert result is None


def test_get_by_id_returns_none_when_both_tenant_ids_are_incorrect(
    repository,
    assignment,
):
    repository.add(assignment)

    result = repository.get_by_id(
        assignment_id=assignment.assignment_id,
        business_id="clinic",
        client_id="another_client",
    )

    assert result is None




def test_list_by_tenant_returns_all_assignments_for_tenant(
    repository,
):
    assignment_1 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    assignment_2 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_102",
        assigned_by_id="manager_101",
    )

    repository.add(assignment_1)
    repository.add(assignment_2)

    result = repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 2
    assert assignment_1 in result
    assert assignment_2 in result


def test_list_by_tenant_excludes_other_business_assignments(
    repository,
):
    assignment = WorkAssignmentRecord(
        business_id="clinic",
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_tenant_excludes_other_client_assignments(
    repository,
):
    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id="another_hotel",
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_tenant_includes_removed_assignments(
    repository,
):
    now = datetime.now(timezone.utc)

    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
        assigned_at=now,
        created_at=now,
        updated_at=now,
        removed_at=now,
    )

    repository.add(assignment)

    result = repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 1
    assert result[0] == assignment


def test_list_by_tenant_returns_empty_list_when_no_assignments_exist(
    repository,
):
    result = repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []





def test_list_by_task_returns_all_assignments_for_task(repository):
    task_id = uuid4()

    assignment_1 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    assignment_2 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_102",
        assigned_by_id="manager_101",
    )

    repository.add(assignment_1)
    repository.add(assignment_2)

    result = repository.list_by_task(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 2
    assert assignment_1 in result
    assert assignment_2 in result


def test_list_by_task_excludes_assignments_from_other_tasks(repository):
    task_id = uuid4()

    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_task(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_task_excludes_other_business_assignments(repository):
    task_id = uuid4()

    assignment = WorkAssignmentRecord(
        business_id="clinic",
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_task(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_task_excludes_other_client_assignments(repository):
    task_id = uuid4()

    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id="another_hotel",
        task_id=task_id,
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_task(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_task_includes_removed_assignments(repository):
    task_id = uuid4()
    now = datetime.now(timezone.utc)

    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_101",
        assigned_by_id="manager_101",
        assigned_at=now,
        created_at=now,
        updated_at=now,
        removed_at=now,
    )

    repository.add(assignment)

    result = repository.list_by_task(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 1
    assert result[0] == assignment




def test_list_by_staff_returns_all_assignments_for_staff(repository):
    assignment_1 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    assignment_2 = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment_1)
    repository.add(assignment_2)

    result = repository.list_by_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 2
    assert assignment_1 in result
    assert assignment_2 in result


def test_list_by_staff_excludes_other_staff_assignments(repository):
    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_102",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_staff_excludes_other_business_assignments(repository):
    assignment = WorkAssignmentRecord(
        business_id="clinic",
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_staff_excludes_other_client_assignments(repository):
    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id="another_hotel",
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
    )

    repository.add(assignment)

    result = repository.list_by_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_list_by_staff_includes_removed_assignments(repository):
    now = datetime.now(timezone.utc)

    assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=uuid4(),
        staff_id="staff_101",
        assigned_by_id="manager_101",
        assigned_at=now,
        created_at=now,
        updated_at=now,
        removed_at=now,
    )

    repository.add(assignment)

    result = repository.list_by_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 1
    assert result[0] == assignment



def make_updated_assignment(assignment, **changes):
    updated_data = assignment.model_dump()
    updated_data.update(changes)

    return WorkAssignmentRecord.model_validate(updated_data)




def test_update_successfully_changes_lead_status(repository, assignment):
    repository.add(assignment)

    updated_assignment = make_updated_assignment(
        assignment,
        is_lead=True,
    )

    result = repository.update(assignment, updated_assignment)

    assert result.is_lead is True

    stored = repository.get_by_id_unscoped(assignment.assignment_id)

    assert stored == updated_assignment
    assert stored.is_lead is True


def test_update_successfully_marks_assignment_as_removed(
    repository,
    assignment,
):
    repository.add(assignment)

    now = datetime.now(timezone.utc)

    updated_assignment = make_updated_assignment(
        assignment,
        removed_at=now,
        updated_at=now,
    )

    result = repository.update(assignment, updated_assignment)

    assert result.removed_at == now

    stored = repository.get_by_id_unscoped(assignment.assignment_id)

    assert stored == updated_assignment


def test_update_raises_error_for_nonexistent_assignment(
    repository,
    assignment,
):
    updated_assignment = make_updated_assignment(
        assignment,
        is_lead=True,
    )

    with pytest.raises(
        ValueError,
        match="Assignment does not exist in repository",
    ):
        repository.update(assignment, updated_assignment)


@pytest.mark.parametrize(
    "field, new_value",
    [
        ("assignment_id", uuid4()),
        ("business_id", "clinic"),
        ("client_id", "another_hotel"),
        ("task_id", uuid4()),
        ("staff_id", "staff_999"),
    ],
)
def test_update_rejects_identity_changes(
    repository,
    assignment,
    field,
    new_value,
):
    repository.add(assignment)

    updated_assignment = make_updated_assignment(
        assignment,
        **{field: new_value},
    )

    with pytest.raises(
        ValueError,
        match="Assignment identity and ownership cannot be changed",
    ):
        repository.update(assignment, updated_assignment)


@pytest.mark.parametrize(
    "assignment_value, updated_value",
    [
        ("not an assignment", None),
        (None, "not an assignment"),
    ],
)
def test_update_rejects_invalid_record_types(
    repository,
    assignment,
    assignment_value,
    updated_value,
):
    with pytest.raises(TypeError):
        repository.update(assignment_value or assignment, updated_value or assignment)




@pytest.mark.parametrize(
    "invalid_assignment, invalid_updated_assignment",
    [
        ("not an assignment", None),
        (None, "not an assignment"),
    ],
)
def test_update_rejects_invalid_record_types(
    repository,
    assignment,
    invalid_assignment,
    invalid_updated_assignment,
):
    with pytest.raises(TypeError):
        repository.update(
            invalid_assignment if invalid_assignment is not None else assignment,
            invalid_updated_assignment,
        )



from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent.activity_logs import ActivityActorType
from agent.operational_tasks import OperationalTaskStatus
from agent.work_assignments import WorkAssignmentRecord, WorkAssignmentStatus
from agent.work_assignment_repository import (
    InMemoryWorkAssignmentRepository,
)
from agent.work_assignment_service import WorkAssignmentService
from agent.staff_authorization_policy import StaffAuthorizationPolicy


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
def department_authorization_policy():
    return Mock(spec=DepartmentAuthorizationPolicy)

@pytest.fixture
def department_service(department_repository, activity_log_service, department_authorization_policy):
    return DepartmentService(department_repository, activity_log_service, department_authorization_policy=department_authorization_policy)


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )


@pytest.fixture
def user_repository():
    return InMemoryUserRepository()

@pytest.fixture
def user_service(user_repository):
    return UserService(user_repository)


@pytest.fixture
def staff_authorization_policy():
    return Mock(spec=StaffAuthorizationPolicy)


@pytest.fixture
def staff_service(
    staff_repository,
    department_service,
    actor_context,
    activity_log_service,
    user_service,
    staff_authorization_policy,
):
    department = department_service.create_department(
        name="Reception",
        code="REC",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=actor_context,
    )

    service = StaffService(
        staff_repository,
        department_service,
        activity_log_service=activity_log_service,
        user_service=user_service,
        staff_authorization_policy=staff_authorization_policy,
        

    )

    for staff_id, name, email in [
        ("staff_101", "Rahul Sharma", "rahul@example.com"),
        ("staff_102", "Amit Kumar", "amit@example.com"),
        ("staff_103", "Priya Singh", "priya@example.com"),
    ]:

        service.create_staff(
            staff_id=staff_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=actor_context,
            full_name=name,
            department_id=department.department_id,
            role=StaffRole.RECEPTIONIST,
            email=email,
            phone="9876543210",
        )

    return service


@pytest.fixture
def second_active_staff(
    staff_service,
    department_service,
):
    department = department_service.create_department(
        name="Housekeeping",
        code="HK",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    return staff_service.create_staff(
        staff_id="staff_104",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        full_name="Amit Kumar",
        department_id=department.department_id,
        role=StaffRole.HOUSEKEEPING_ATTENDANT,
    )


@pytest.fixture
def another_tenant_staff(
    staff_service,
    department_service,
):
    department = department_service.create_department(
        name="Reception",
        code="REC",
        business_id=BUSINESS_ID,
        client_id="taj",
    )

    return staff_service.create_staff(
        staff_id="staff_202",
        business_id=BUSINESS_ID,
        client_id="taj",
        full_name="Priya Sharma",
        department_id=department.department_id,
        role=StaffRole.RECEPTIONIST,
    )



class FakeOperationalTaskService:

    def __init__(self, task=None):
        self.task = task
        self.requested = []

    def get_task(self, task_id, business_id, client_id):
        self.requested.append(
            (task_id, business_id, client_id)
        )

        if (
            self.task is None
            or self.task.task_id != task_id
            or self.task.business_id != business_id
            or self.task.client_id != client_id
        ):
            raise ValueError(
                "Operational task does not exist within this tenant"
            )

        return self.task


@pytest.fixture
def repository():
    return InMemoryWorkAssignmentRepository()




@pytest.fixture
def operational_task():
    return SimpleNamespace(
        task_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        status=OperationalTaskStatus.OPEN,
    )


@pytest.fixture
def operational_task_service(operational_task):
    return FakeOperationalTaskService(operational_task)


@pytest.fixture
def activity_log_service():
    return FakeActivityLogService()





class FakeActivityLogService:

    def __init__(self):
        self.events = []

    def log_activity(self, **kwargs):
        self.events.append(kwargs)


@pytest.fixture
def assignment_activity_log_service():
    return FakeActivityLogService()

@pytest.fixture
def assignment_authorization_policy():
    return Mock()


@pytest.fixture
def work_assignment_service(
    repository,
    staff_service,
    operational_task_service,
    assignment_activity_log_service,
    assignment_authorization_policy,
):
    return WorkAssignmentService(
        repository=repository,
        operational_task_service=operational_task_service,
        activity_log_service=assignment_activity_log_service,
        staff_service=staff_service,
        assignment_authorization_policy=assignment_authorization_policy,
    )


@pytest.fixture
def assignment_actor():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_101",
        user_id="user_101",
        staff_id="staff_101",
        staff_role=StaffRole.RECEPTIONIST,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )    




def test_first_assignment_automatically_becomes_lead(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    result = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    assert isinstance(result, WorkAssignmentRecord)
    assert result.task_id == task_id
    assert result.staff_id == "staff_101"
    assert result.is_lead is True
    assert result.removed_at is None

    stored = repository.get_by_id(
        result.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == result




def test_subsequent_assignment_becomes_collaborator(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    first = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    assert first.is_lead is True
    assert second.is_lead is False




def test_assign_staff_rejects_duplicate_active_assignment(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Staff member already has an active assignment",
    ):
        work_assignment_service.assign_staff(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            **assignment_actor,
        )




def test_assign_staff_creates_new_record_after_previous_removal(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    first = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    now = datetime.now(timezone.utc)

    removed = WorkAssignmentRecord.model_validate({
        **first.model_dump(),
        "removed_at": now,
        "updated_at": now,
    })

    repository.update(first, removed)

    second = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    assert second.assignment_id != first.assignment_id
    assert second.staff_id == first.staff_id
    assert second.is_lead is True

    history = repository.list_by_task(
        task_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert len(history) == 2
    assert history[0].removed_at is not None
    assert history[1].removed_at is None




def test_assign_staff_rejects_existing_assignments_without_lead(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    existing = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_101",
        assigned_by_id="manager_101",
        is_lead=False,
    )

    repository.add(existing)

    with pytest.raises(
        ValueError,
        match="Active assignments must have exactly one lead",
    ):
        work_assignment_service.assign_staff(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_102",
            **assignment_actor,
        )



def test_assign_staff_rejects_multiple_existing_leads(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    for staff_id in ("staff_101", "staff_102"):
        repository.add(
            WorkAssignmentRecord(
                business_id=BUSINESS_ID,
                client_id=CLIENT_ID,
                task_id=task_id,
                staff_id=staff_id,
                assigned_by_id="manager_101",
                is_lead=True,
            )
        )

    with pytest.raises(
        ValueError,
        match="Active assignments must have exactly one lead",
    ):
        work_assignment_service.assign_staff(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_103",
            **assignment_actor,
        )



@pytest.mark.parametrize(
    "status",
    [
        OperationalTaskStatus.COMPLETED,
        OperationalTaskStatus.CANCELLED,
    ],
)
def test_assign_staff_rejects_terminal_tasks(repository, status, assignment_actor):

    task_service = FakeOperationalTaskService(
        task=SimpleNamespace(status=status)
    )

    service = WorkAssignmentService(
        repository=repository,
        operational_task_service=task_service,
        activity_log_service=FakeActivityLogService(),
        staff_service=staff_service,
    )

    with pytest.raises(
        ValueError,
        match="Cannot assign staff to a terminal task",
    ):
        service.assign_staff(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            **assignment_actor,
        )





def test_assign_staff_creates_activity_log(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    result = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    events = work_assignment_service.activity_log_service.events

    assert len(events) == 1

    event = events[0]

    assert event["business_id"] == BUSINESS_ID
    assert event["client_id"] == CLIENT_ID
    assert event["actor_type"] == ActivityActorType.SYSTEM
    assert event["actor_id"] == "system:test"
    assert event["action"] == "assigned"
    assert event["category"].value == "work_assignment"
    assert event["entity_type"] == "work_assignment"
    assert event["entity_id"] == str(result.assignment_id)




def test_same_staff_can_be_assigned_to_multiple_operational_tasks(
    work_assignment_service,
    assignment_actor,
):
    task_id_1 = uuid4()
    task_id_2 = uuid4()

    assignment_1 = work_assignment_service.assign_staff(
        task_id=task_id_1,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    assignment_2 = work_assignment_service.assign_staff(
        task_id=task_id_2,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    assert assignment_1.staff_id == "staff_101"
    assert assignment_2.staff_id == "staff_101"

    assert assignment_1.task_id != assignment_2.task_id
    assert assignment_1.assignment_id != assignment_2.assignment_id

    # Each task has its own independent lead.
    assert assignment_1.is_lead is True
    assert assignment_2.is_lead is True





def test_get_task_assignments_returns_task_history(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    first = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    result = work_assignment_service.get_task_assignments(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 2
    assert first in result
    assert second in result


def test_get_task_assignments_returns_empty_list_for_unknown_task(
    work_assignment_service,
):
    result = work_assignment_service.get_task_assignments(
        task_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []


def test_get_staff_assignments_returns_all_staff_assignments(
    work_assignment_service,
    assignment_actor,
):
    task_id_1 = uuid4()
    task_id_2 = uuid4()

    first = work_assignment_service.assign_staff(
        task_id=task_id_1,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=task_id_2,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    result = work_assignment_service.get_staff_assignments(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(result) == 2
    assert first in result
    assert second in result


def test_get_staff_assignments_returns_empty_list_for_unknown_staff(
    work_assignment_service,
):
    result = work_assignment_service.get_staff_assignments(
        staff_id="staff_unknown",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert result == []






def test_remove_collaborator_marks_assignment_as_removed(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    lead = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    collaborator = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    result = work_assignment_service.remove_assignment(
        assignment_id=collaborator.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        **assignment_actor,
    )

    assert result.removed_at is not None
    assert result.updated_at >= result.removed_at
    assert result.is_lead is False

    # The lead must remain active.
    stored_lead = repository.get_by_id(
        lead.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored_lead.removed_at is None
    assert stored_lead.is_lead is True


def test_remove_only_active_lead_is_allowed(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    lead = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    result = work_assignment_service.remove_assignment(
        assignment_id=lead.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        **assignment_actor,
    )

    assert result.removed_at is not None

    active_assignments = [
        item
        for item in repository.list_by_task(
            task_id,
            BUSINESS_ID,
            CLIENT_ID,
        )
        if item.removed_at is None
    ]

    assert active_assignments == []


def test_remove_lead_rejects_when_collaborators_exist(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    lead = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Designate another lead first",
    ):
        work_assignment_service.remove_assignment(
            assignment_id=lead.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            **assignment_actor,
        )


def test_remove_assignment_rejects_already_removed_assignment(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    assignment = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    work_assignment_service.remove_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        **assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="already been removed",
    ):
        work_assignment_service.remove_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            **assignment_actor,
        )


def test_remove_assignment_rejects_unknown_assignment(
    work_assignment_service,
    assignment_actor,
):
    with pytest.raises(
        ValueError,
        match="Work assignment not found",
    ):
        work_assignment_service.remove_assignment(
            assignment_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            **assignment_actor,
        )


def test_remove_assignment_preserves_history(
    work_assignment_service,
    repository,
    assignment_actor,
):
    assignment = work_assignment_service.assign_staff(
        task_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    work_assignment_service.remove_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        **assignment_actor,
    )

    history = repository.list_by_task(
        assignment.task_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert len(history) == 1
    assert history[0].assignment_id == assignment.assignment_id
    assert history[0].removed_at is not None


def test_remove_assignment_creates_activity_log(
    work_assignment_service,
    assignment_actor,
):
    assignment = work_assignment_service.assign_staff(
        task_id=uuid4(),
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    work_assignment_service.remove_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        **assignment_actor,
    )

    events = work_assignment_service.activity_log_service.events

    assert len(events) == 2

    event = events[-1]

    assert event["business_id"] == BUSINESS_ID
    assert event["client_id"] == CLIENT_ID
    assert event["action"] == "removed"
    assert event["category"].value == "work_assignment"
    assert event["entity_type"] == "work_assignment"
    assert event["entity_id"] == str(assignment.assignment_id)
    assert event["metadata"]["task_id"] == str(assignment.task_id)
    assert event["metadata"]["staff_id"] == "staff_101"








def test_designate_existing_collaborator_as_lead(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    first = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    result = work_assignment_service.designate_lead(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    assert result.assignment_id == second.assignment_id
    assert result.is_lead is True

    updated_first = repository.get_by_id(
        first.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert updated_first.is_lead is False

    active_assignments = [
        item
        for item in repository.list_by_task(
            task_id,
            BUSINESS_ID,
            CLIENT_ID,
        )
        if item.removed_at is None
    ]

    active_leads = [
        item for item in active_assignments if item.is_lead
    ]

    assert len(active_leads) == 1
    assert active_leads[0].staff_id == "staff_102"


def test_designate_current_lead_again_does_not_create_unnecessary_update(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    lead = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    previous_updated_at = lead.updated_at

    result = work_assignment_service.designate_lead(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    assert result.assignment_id == lead.assignment_id
    assert result.is_lead is True
    assert result.updated_at == previous_updated_at

    # Only the original assignment event should exist.
    assert len(work_assignment_service.activity_log_service.events) == 1


def test_designate_unassigned_staff_as_lead_rejected(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Staff member must have an active assignment",
    ):
        work_assignment_service.designate_lead(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_999",
            **assignment_actor,
        )


def test_designate_lead_rejects_task_without_assignments(
    work_assignment_service,
    assignment_actor,
):
    with pytest.raises(
        ValueError,
        match="No active assignments found",
    ):
        work_assignment_service.designate_lead(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            **assignment_actor,
        )


@pytest.mark.parametrize(
    "status",
    [
        OperationalTaskStatus.COMPLETED,
        OperationalTaskStatus.CANCELLED,
    ],
)
def test_designate_lead_rejects_terminal_tasks(
    repository,
    status,
    assignment_actor,
):
    task_service = FakeOperationalTaskService(
        task=SimpleNamespace(status=status)
    )

    service = WorkAssignmentService(
        repository=repository,
        operational_task_service=task_service,
        activity_log_service=FakeActivityLogService(),
        staff_service=staff_service,
    )

    with pytest.raises(
        ValueError,
        match="Cannot designate lead for a terminal task",
    ):
        service.designate_lead(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            **assignment_actor,
        )


def test_designate_lead_creates_activity_log_with_old_and_new_leads(
    work_assignment_service,
    assignment_actor,
):
    task_id = uuid4()

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    work_assignment_service.designate_lead(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    events = work_assignment_service.activity_log_service.events

    assert len(events) == 3

    event = events[-1]

    assert event["action"] == "lead_designated"
    assert event["category"].value == "work_assignment"
    assert event["metadata"]["previous_lead_staff_id"] == "staff_101"
    assert event["metadata"]["new_lead_staff_id"] == "staff_102"
    assert event["metadata"]["new_lead_assignment_id"] == str(
        second.assignment_id
    )


def test_assign_staff_rejects_nonexistent_staff(
    work_assignment_service,
    assignment_actor,
):
    with pytest.raises(ValueError, match="Staff member not found"):
        work_assignment_service.assign_staff(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_999",
            **assignment_actor,
        )


def test_assign_staff_rejects_inactive_staff(
    work_assignment_service,
    staff_service,
    assignment_actor,
):
    staff_service.deactivate_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    with pytest.raises(ValueError, match="inactive staff"):
        work_assignment_service.assign_staff(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            **assignment_actor,
        )


def test_assign_staff_rejects_cross_tenant_staff(
    work_assignment_service,
    another_tenant_staff,
    assignment_actor,
):
    with pytest.raises(ValueError, match="Staff member not found"):
        work_assignment_service.assign_staff(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id=another_tenant_staff.staff_id,
            **assignment_actor,
        )









def test_designate_lead_rejects_inactive_staff(
    work_assignment_service,
    staff_service,
    assignment_actor,
):
    task_id = uuid4()

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        **assignment_actor,
    )

    staff_service.deactivate_staff(
        staff_id="staff_102",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    with pytest.raises(ValueError, match="inactive staff"):
        work_assignment_service.designate_lead(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_102",
            **assignment_actor,
        )



def test_designate_lead_rejects_nonexistent_staff(
    work_assignment_service,
    repository,
    assignment_actor,
):
    task_id = uuid4()

    work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    now = datetime.now(timezone.utc)

    orphan_assignment = WorkAssignmentRecord(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        task_id=task_id,
        staff_id="staff_999",
        assigned_by_id="manager_101",
        assigned_at=now,
        created_at=now,
        updated_at=now,
    )

    repository.add(orphan_assignment)

    with pytest.raises(ValueError, match="Staff member not found"):
        work_assignment_service.designate_lead(
            task_id=task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_999",
            **assignment_actor,
        )



def test_historical_assignment_remains_accessible_after_staff_deactivation(
    work_assignment_service,
    staff_service,
    assignment_actor,
):
    task_id = uuid4()

    assignment = work_assignment_service.assign_staff(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        **assignment_actor,
    )

    staff_service.deactivate_staff(
        staff_id="staff_101",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assignments = work_assignment_service.get_task_assignments(
        task_id=task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(assignments) == 1
    assert assignments[0].assignment_id == assignment.assignment_id
    assert assignments[0].staff_id == "staff_101"




def test_first_assigned_staff_becomes_lead(
    work_assignment_service,
    assignment_actor,
    operational_task,
    assignment_authorization_policy,
    activity_log_service,
    repository,
):
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        actor_context=assignment_actor,
    )

    assert assignment.staff_id == "staff_101"
    assert assignment.is_lead is True
    assert assignment.task_id == operational_task.task_id

    saved = repository.list_by_task(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(saved) == 1

    assignment_authorization_policy.authorize_assignment_action.assert_called_once_with(
        actor=assignment_actor,
        permission=Permission.WORK_ASSIGNMENT_ASSIGN,
        task=operational_task,
    )

    assert len(activity_log_service.events) == 1
    assert activity_log_service.events[0]["action"] == "assigned"





def test_second_assigned_staff_does_not_become_lead(
    work_assignment_service,
    assignment_actor,
    operational_task,
    assignment_authorization_policy,
    repository,
):
    first = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        actor_context=assignment_actor,
    )

    second = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        actor_context=assignment_actor,
    )

    assert first.is_lead is True
    assert second.is_lead is False

    saved = repository.list_by_task(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert len(saved) == 2
    assert sum(item.is_lead for item in saved) == 1





def test_duplicate_active_assignment_is_rejected(
    work_assignment_service,
    assignment_actor,
    operational_task,
):
    work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_101",
        actor_context=assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="already has an active assignment",
    ):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            actor_context=assignment_actor,
        )





@pytest.mark.parametrize(
    "status",
    [
        OperationalTaskStatus.COMPLETED,
        OperationalTaskStatus.CANCELLED,
    ],
)
def test_assignment_to_terminal_task_is_rejected(
    work_assignment_service,
    operational_task,
    assignment_actor,
    status,
    assignment_authorization_policy,
    repository,
):
    operational_task.status = status

    with pytest.raises(
        ValueError,
        match="Cannot assign staff to a terminal task",
    ):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            actor_context=assignment_actor,
        )

    # Authorization must happen before lifecycle validation.
    assignment_authorization_policy.authorize_assignment_action.assert_called_once()

    assert repository.list_by_task(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    ) == []





def test_assigning_nonexistent_staff_is_rejected(
    work_assignment_service,
    assignment_actor,
    operational_task,
    staff_service,
):
    with pytest.raises(
        ValueError,
        match="Staff member not found",
    ):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="unknown_staff",
            actor_context=assignment_actor,
        )




def test_assigning_inactive_staff_is_rejected(
    work_assignment_service,
    assignment_actor,
    operational_task,
    staff_service,
    monkeypatch,
):
    inactive_staff = SimpleNamespace(
        staff_id="staff_101",
        is_active=False,
    )

    monkeypatch.setattr(
        staff_service,
        "get_staff",
        lambda **kwargs: inactive_staff,
    )

    with pytest.raises(
        ValueError,
        match="Cannot assign inactive staff",
    ):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            actor_context=assignment_actor,
        )




def test_unauthorized_actor_cannot_assign_staff(
    work_assignment_service,
    assignment_actor,
    operational_task,
    assignment_authorization_policy,
    activity_log_service,
    repository,
):
    assignment_authorization_policy.authorize_assignment_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_101",
            actor_context=assignment_actor,
        )

    assert repository.list_by_task(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    ) == []

    assert activity_log_service.events == []




@pytest.mark.parametrize(
    "lead_flags",
    [
        [False],
        [True, True],
    ],
)
def test_invalid_existing_lead_configuration_is_rejected(
    work_assignment_service,
    assignment_actor,
    operational_task,
    repository,
    lead_flags,
):
    for index, is_lead in enumerate(lead_flags):
        repository.add(
            WorkAssignmentRecord(
                assignment_id=uuid4(),
                business_id=BUSINESS_ID,
                client_id=CLIENT_ID,
                task_id=operational_task.task_id,
                staff_id=f"existing_staff_{index}",
                is_lead=is_lead,
                assigned_by_id="staff_101",
                assigned_at=datetime.now(timezone.utc),
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
        )

    with pytest.raises(
        ValueError,
        match="exactly one lead",
    ):
        work_assignment_service.assign_staff(
            task_id=operational_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            staff_id="staff_103",
            actor_context=assignment_actor,
        )



def test_staff_can_start_own_assignment(
    work_assignment_service,
    repository,
    assignment_actor,
    operational_task,
    assignment_activity_log_service,
):
    # Arrange: Create assignment.
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=assignment_actor.staff_id,
        actor_context=assignment_actor,
    )

    # Act: Start assigned work.
    result = work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    # Assert: Updated assignment.
    assert result.status == WorkAssignmentStatus.IN_PROGRESS
    assert result.started_at is not None
    assert result.started_at.tzinfo is not None
    assert result.updated_at >= result.started_at

    # Assert: Repository updated.
    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == result

    # Assert: Activity recorded.
    events = [
        event
        for event in assignment_activity_log_service.events
        if event.get("entity_id") == str(assignment.assignment_id)
        and event.get("action") == "status_changed"
    ]

    assert len(events) == 1

    event = events[0]

    assert event["description"] == "Staff started assigned work"

    assert event["changes"]["status"] == {
        "old": "assigned",
        "new": "in_progress",
    }

    assert event["actor_type"] == ActivityActorType.STAFF
    assert event["actor_id"] == assignment_actor.actor_id
    assert event["staff_id"] == assignment_actor.staff_id
    assert event["user_id"] == assignment_actor.user_id



def test_staff_cannot_start_another_staff_assignment(
    work_assignment_service,
    repository,
    assignment_actor,
    operational_task,
    staff_service,
):
    # Arrange: Assign work to staff_102.
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id="staff_102",
        actor_context=assignment_actor,
    )

    original = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    # Different staff identity.
    another_actor = ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_101",
        user_id="user_101",
        staff_id="staff_101",
        staff_role=StaffRole.RECEPTIONIST,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    # Act + Assert.
    with pytest.raises(AuthorizationError):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=another_actor,
        )

    # Repository must remain unchanged.
    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == original



def test_staff_can_complete_own_assignment(
    work_assignment_service,
    repository,
    assignment_actor,
    operational_task,
    assignment_activity_log_service,
):
    # Arrange: Create assignment.
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=assignment_actor.staff_id,
        actor_context=assignment_actor,
    )

    # Start assignment.
    started = work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    # Act: Complete assignment.
    result = work_assignment_service.complete_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
        completion_note="Room cleaning completed.",
    )

    # Assert: Updated lifecycle.
    assert result.status == WorkAssignmentStatus.COMPLETED
    assert result.started_at == started.started_at
    assert result.completed_at is not None
    assert result.completed_at >= result.started_at

    assert result.completed_by_id == assignment_actor.actor_id
    assert result.completion_note == "Room cleaning completed."

    # Assert: Persisted record.
    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == result

    # Assert: Completion activity.
    events = [
        event
        for event in assignment_activity_log_service.events
        if event.get("entity_id") == str(assignment.assignment_id)
        and event.get("description") == "Staff completed assigned work"
    ]

    assert len(events) == 1

    event = events[0]

    assert event["changes"]["status"] == {
        "old": "in_progress",
        "new": "completed",
    }

    assert event["reason"] == "Room cleaning completed."
    assert event["actor_id"] == assignment_actor.actor_id



def test_assigned_work_cannot_be_completed_without_starting(
    work_assignment_service,
    repository,
    assignment_actor,
    operational_task,
):
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=assignment_actor.staff_id,
        actor_context=assignment_actor,
    )

    original = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress assignments can be completed",
    ):
        work_assignment_service.complete_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == original



def test_assignment_cannot_be_started_twice(
    work_assignment_service,
    repository,
    assignment_actor,
    operational_task,
):
    assignment = work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=assignment_actor.staff_id,
        actor_context=assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    stored_before = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    with pytest.raises(
        ValueError,
        match="Only assigned work can be started",
    ):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored_after = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored_after == stored_before




from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from agent.work_assignments import (
    WorkAssignmentRecord,
    WorkAssignmentStatus,
)


def make_assignment(**overrides):
    data = {
        "business_id": "hotel",
        "client_id": "taj",
        "task_id": uuid4(),
        "staff_id": "staff_101",
        "assigned_by_id": "manager_001",
    }

    data.update(overrides)

    return WorkAssignmentRecord(**data)


def test_new_assignment_defaults_to_assigned():
    assignment = make_assignment()

    assert assignment.status == WorkAssignmentStatus.ASSIGNED
    assert assignment.started_at is None
    assert assignment.completed_at is None
    assert assignment.completed_by_id is None
    assert assignment.completion_note is None
    assert assignment.removed_at is None



def test_in_progress_assignment_requires_started_at():
    with pytest.raises(ValueError, match="started_at"):
        make_assignment(
            status=WorkAssignmentStatus.IN_PROGRESS
        )



@pytest.mark.parametrize(
    "overrides",
    [
        {
            "started_at": datetime.now(timezone.utc),
        },
        {
            "started_at": datetime.now(timezone.utc),
            "completed_at": datetime.now(timezone.utc),
        },
    ],
)
def test_completed_assignment_requires_completion_metadata(overrides):
    with pytest.raises(ValueError):
        make_assignment(
            status=WorkAssignmentStatus.COMPLETED,
            **overrides,
        )


def test_valid_completed_assignment():
    now = datetime.now(timezone.utc)

    assignment = make_assignment(
        status=WorkAssignmentStatus.COMPLETED,
        started_at=now,
        completed_at=now + timedelta(minutes=20),
        completed_by_id="staff_101",
        completion_note="Work completed successfully.",
        created_at=now - timedelta(minutes=5),
        assigned_at=now - timedelta(minutes=4),
        updated_at=now + timedelta(minutes=20),
    )

    assert assignment.status == WorkAssignmentStatus.COMPLETED
    assert assignment.completed_by_id == "staff_101"



def test_completion_timestamp_cannot_precede_start():
    now = datetime.now(timezone.utc)

    with pytest.raises(
        ValueError,
        match="Completion timestamp cannot precede start",
    ):
        make_assignment(
            status=WorkAssignmentStatus.COMPLETED,
            created_at=now,
            assigned_at=now,
            started_at=now + timedelta(minutes=10),
            completed_at=now + timedelta(minutes=5),
            completed_by_id="staff_101",
            updated_at=now + timedelta(minutes=15),
        )


def test_naive_started_at_is_rejected():
    with pytest.raises(
        ValueError,
        match="Timestamp must be timezone-aware",
    ):
        make_assignment(
            status=WorkAssignmentStatus.IN_PROGRESS,
            started_at=datetime.now(),
        )



def test_completion_note_requires_completed_at():
    with pytest.raises(
        ValueError,
        match="Completion notes require completion metadata",
    ):
        make_assignment(
            status=WorkAssignmentStatus.ASSIGNED,
            completion_note="Finished cleaning.",
        )



def test_removed_assignment_retains_existing_status():
    now = datetime.now(timezone.utc)

    assignment = make_assignment(
        status=WorkAssignmentStatus.ASSIGNED,
        created_at=now,
        assigned_at=now,
        updated_at=now + timedelta(minutes=5),
        removed_at=now + timedelta(minutes=5),
    )

    assert assignment.status == WorkAssignmentStatus.ASSIGNED
    assert assignment.removed_at is not None



def create_test_assignment(
    work_assignment_service,
    operational_task,
    assignment_actor,
    staff_id="staff_101",
):
    return work_assignment_service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=staff_id,
        actor_context=assignment_actor,
    )



def test_start_assignment_permission_denied(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
    assignment_authorization_policy,
    assignment_activity_log_service,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    original = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assignment_authorization_policy.reset_mock()
    assignment_authorization_policy.authorize_assignment_action.side_effect = (
        AuthorizationError()
    )

    with pytest.raises(AuthorizationError):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == original

    assert not any(
        event.get("action") == "status_changed"
        for event in assignment_activity_log_service.events
    )



def test_assignment_cannot_be_started_from_another_tenant(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Work assignment not found",
    ):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id="another-client",
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored.status == WorkAssignmentStatus.ASSIGNED



def test_removed_assignment_cannot_be_started(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    removed = work_assignment_service.remove_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    assert removed.removed_at is not None

    with pytest.raises(
        ValueError,
        match="Removed assignments cannot be started",
    ):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored.removed_at is not None
    assert stored.status == WorkAssignmentStatus.ASSIGNED



def test_removed_assignment_cannot_be_completed(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    work_assignment_service.remove_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Removed assignments cannot be completed",
    ):
        work_assignment_service.complete_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored.status == WorkAssignmentStatus.IN_PROGRESS
    assert stored.removed_at is not None



@pytest.mark.parametrize(
    "task_status",
    [
        OperationalTaskStatus.AWAITING_VERIFICATION,
        OperationalTaskStatus.COMPLETED,
        OperationalTaskStatus.CANCELLED,
    ],
)
def test_assignment_cannot_start_when_parent_task_is_terminal(
    work_assignment_service,
    repository,
    operational_task,
    operational_task_service,
    assignment_actor,
    task_status,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    operational_task_service.task.status = task_status

    with pytest.raises(
        ValueError,
        match="Cannot start an assignment",
    ):
        work_assignment_service.start_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored.status == WorkAssignmentStatus.ASSIGNED


@pytest.mark.parametrize(
    "task_status",
    [
        OperationalTaskStatus.AWAITING_VERIFICATION,
        OperationalTaskStatus.COMPLETED,
        OperationalTaskStatus.CANCELLED,
    ],
)
def test_assignment_cannot_complete_when_parent_task_is_terminal(
    work_assignment_service,
    repository,
    operational_task,
    operational_task_service,
    assignment_actor,
    task_status,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    operational_task_service.task.status = task_status

    with pytest.raises(
        ValueError,
        match="Cannot complete an assignment",
    ):
        work_assignment_service.complete_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored.status == WorkAssignmentStatus.IN_PROGRESS



def test_whitespace_completion_note_is_rejected(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    original = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    with pytest.raises(
        ValueError,
        match="Completion note cannot contain only whitespace",
    ):
        work_assignment_service.complete_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
            completion_note="   ",
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == original


def test_completed_assignment_cannot_be_completed_twice(
    work_assignment_service,
    repository,
    operational_task,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    completed = work_assignment_service.complete_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress assignments can be completed",
    ):
        work_assignment_service.complete_assignment(
            assignment_id=assignment.assignment_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_context=assignment_actor,
        )

    stored = repository.get_by_id(
        assignment.assignment_id,
        BUSINESS_ID,
        CLIENT_ID,
    )

    assert stored == completed



def test_completing_assignment_does_not_complete_parent_task(
    work_assignment_service,
    operational_task,
    operational_task_service,
    assignment_actor,
):
    assignment = create_test_assignment(
        work_assignment_service,
        operational_task,
        assignment_actor,
    )

    work_assignment_service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    work_assignment_service.complete_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    assert (
        operational_task_service.task.status
        == OperationalTaskStatus.OPEN
    )



from agent.activity_log_repository import (
    InMemoryActivityLogRepository,
)
from agent.activity_log_service import ActivityLogService


def test_assignment_lifecycle_creates_valid_activity_records(
    repository,
    staff_service,
    operational_task_service,
    assignment_authorization_policy,
    operational_task,
    assignment_actor,
):
    # Use the real ActivityLogService and repository.
    activity_repository = InMemoryActivityLogRepository()
    real_activity_service = ActivityLogService(activity_repository)

    service = WorkAssignmentService(
        repository=repository,
        operational_task_service=operational_task_service,
        activity_log_service=real_activity_service,
        staff_service=staff_service,
        assignment_authorization_policy=assignment_authorization_policy,
    )

    assignment = service.assign_staff(
        task_id=operational_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        staff_id=assignment_actor.staff_id,
        actor_context=assignment_actor,
    )

    service.start_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    service.complete_assignment(
        assignment_id=assignment.assignment_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_context=assignment_actor,
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="work_assignment",
        entity_id=str(assignment.assignment_id),
    )

    assert len(activities) == 3

    assert [activity.action for activity in activities] == [
        "assigned",
        "status_changed",
        "status_changed",
    ]

    for activity in activities:
        assert activity.actor_type == ActivityActorType.STAFF
        assert activity.actor_id == assignment_actor.actor_id
        assert activity.staff_id == assignment_actor.staff_id
        assert activity.user_id == assignment_actor.user_id
        assert activity.entity_id == str(assignment.assignment_id)