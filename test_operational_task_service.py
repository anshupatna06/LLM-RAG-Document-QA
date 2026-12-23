import pytest

from types import SimpleNamespace
from uuid import uuid4

from agent.operational_tasks import (
    OperationalTaskService,
    InMemoryOperationalTaskRepository,
    OperationalTaskStatus,
    TaskPriority,
    TaskPrioritySource,
)
from unittest.mock import Mock

from agent.activity_logs import (
    ActivityActorType
)

from agent.activity_log_service import ActivityLogService
from agent.activity_log_repository import InMemoryActivityLogRepository

# ------------------------------------------
# TEST TENANT
# ------------------------------------------

BUSINESS_ID = "hotel"
CLIENT_ID = "gardenia"


# ------------------------------------------
# FAKE DEPARTMENT SERVICE
# ------------------------------------------

class FakeDepartmentService:

    def __init__(self):
        self.departments = {}

    def add_department(
        self,
        department_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        is_active=True
    ):
        self.departments[department_id] = {
            "business_id": business_id,
            "client_id": client_id,
            "is_active": is_active
        }

    def validate_active_department(
        self,
        department_id,
        business_id,
        client_id
    ):
        department = self.departments.get(department_id)

        if (
            department is None
            or department["business_id"] != business_id
            or department["client_id"] != client_id
        ):
            raise ValueError("Department not found")

        if not department["is_active"]:
            raise ValueError(
                "Inactive departments cannot receive new tasks"
            )

        return department


# ------------------------------------------
# FAKE LOCATION SERVICE
# ------------------------------------------

class FakeLocationService:

    def __init__(self):
        self.locations = {}

    def add_location(
        self,
        location_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        is_active=True
    ):
        self.locations[location_id] = {
            "business_id": business_id,
            "client_id": client_id,
            "is_active": is_active
        }

    def get_location(
        self,
        location_id,
        business_id,
        client_id
    ):
        location = self.locations.get(location_id)

        if (
            location is None
            or location["business_id"] != business_id
            or location["client_id"] != client_id
        ):
            raise ValueError(
                "Location does not exist within this tenant"
            )

        return SimpleNamespace(**location)


# ------------------------------------------
# FAKE ROOM SERVICE
# ------------------------------------------

class FakeRoomService:

    def __init__(self):
        self.rooms = {}

    def add_room(
        self,
        room_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    ):
        self.rooms[room_id] = {
            "business_id": business_id,
            "client_id": client_id
        }

    def get_room_by_id(
        self,
        room_id,
        business_id,
        client_id
    ):
        room = self.rooms.get(room_id)

        if (
            room is None
            or room["business_id"] != business_id
            or room["client_id"] != client_id
        ):
            return None

        return SimpleNamespace(**room)


# ------------------------------------------
# FIXTURES
# ------------------------------------------

@pytest.fixture
def repository():
    return InMemoryOperationalTaskRepository()


@pytest.fixture
def department_service():
    return FakeDepartmentService()


@pytest.fixture
def location_service():
    return FakeLocationService()


@pytest.fixture
def room_service():
    return FakeRoomService()

@pytest.fixture
def authorization_policy():
    return Mock()


@pytest.fixture
def service(
    repository,
    department_service,
    location_service,
    room_service,
    activity_log_service,
    authorization_policy
    
):
    return OperationalTaskService(
        repository=repository,
        department_service=department_service,
        location_service=location_service,
        room_service=room_service,
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy
    )


@pytest.fixture
def department_id(department_service):
    department_id = uuid4()

    department_service.add_department(department_id)

    return department_id


@pytest.fixture
def location_id(location_service):
    location_id = uuid4()

    location_service.add_location(location_id)

    return location_id


@pytest.fixture
def room_id(room_service):
    room_id = uuid4()

    room_service.add_room(room_id)

    return room_id


# ------------------------------------------
# HELPER: CREATE TASK
# ------------------------------------------

def create_test_task(
    service,
    department_id,
    **kwargs
):
    return service.create_task(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=department_id,
        title="Clean guest room",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:test",
        requires_verification=True,
        **kwargs
    )


# ------------------------------------------
# TEST 1: DEPARTMENT-LEVEL TASK
# ------------------------------------------

def test_create_department_level_task(
    service,
    department_id,
    repository
):

    task = create_test_task(
        service,
        department_id
    )

    assert task.department_id == department_id
    assert task.room_id is None
    assert task.location_id is None
    assert task.status == OperationalTaskStatus.OPEN
    assert task.priority == TaskPriority.NORMAL
    assert task.priority_source == TaskPrioritySource.SYSTEM

    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 2: TASK TARGETING A ROOM
# ------------------------------------------

def test_create_task_with_valid_room(
    service,
    department_id,
    room_id,
    repository
):

    task = create_test_task(
        service,
        department_id,
        room_id=room_id
    )

    assert task.room_id == room_id
    assert task.location_id is None
    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 3: TASK TARGETING A LOCATION
# ------------------------------------------

def test_create_task_with_valid_location(
    service,
    department_id,
    location_id,
    repository
):

    task = create_test_task(
        service,
        department_id,
        location_id=location_id
    )

    assert task.location_id == location_id
    assert task.room_id is None
    assert len(repository.storage) == 1


# ------------------------------------------
# TEST 4: INACTIVE DEPARTMENT
# ------------------------------------------

def test_create_task_rejects_inactive_department(
    service,
    department_service,
    department_id,
    repository
):

    department_service.departments[department_id]["is_active"] = False

    with pytest.raises(
        ValueError,
        match="Inactive departments"
    ):
        create_test_task(service, department_id)

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 5: INACTIVE LOCATION
# ------------------------------------------

def test_create_task_rejects_inactive_location(
    service,
    location_service,
    department_id,
    location_id,
    repository
):

    location_service.locations[location_id]["is_active"] = False

    with pytest.raises(
        ValueError,
        match="Inactive locations"
    ):
        create_test_task(
            service,
            department_id,
            location_id=location_id
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 6: NONEXISTENT ROOM
# ------------------------------------------

def test_create_task_rejects_nonexistent_room(
    service,
    department_id,
    repository
):

    with pytest.raises(
        ValueError,
        match="Room does not exist"
    ):
        create_test_task(
            service,
            department_id,
            room_id=uuid4()
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 7: NONEXISTENT LOCATION
# ------------------------------------------

def test_create_task_rejects_nonexistent_location(
    service,
    department_id,
    repository
):

    with pytest.raises(
        ValueError,
        match="Location does not exist"
    ):
        create_test_task(
            service,
            department_id,
            location_id=uuid4()
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 8: WRONG TENANT DEPARTMENT
# ------------------------------------------

def test_create_task_rejects_department_from_another_tenant(
    service,
    department_service,
    repository
):

    foreign_department_id = uuid4()

    department_service.add_department(
        foreign_department_id,
        business_id="hotel",
        client_id="another_client"
    )

    with pytest.raises(ValueError, match="Department not found"):
        create_test_task(
            service,
            foreign_department_id
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 9: WRONG TENANT LOCATION
# ------------------------------------------

def test_create_task_rejects_location_from_another_tenant(
    service,
    location_service,
    department_id,
    repository
):

    foreign_location_id = uuid4()

    location_service.add_location(
        foreign_location_id,
        business_id="hotel",
        client_id="another_client"
    )

    with pytest.raises(ValueError, match="does not exist"):
        create_test_task(
            service,
            department_id,
            location_id=foreign_location_id
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 10: WRONG TENANT ROOM
# ------------------------------------------

def test_create_task_rejects_room_from_another_tenant(
    service,
    room_service,
    department_id,
    repository
):

    foreign_room_id = uuid4()

    room_service.add_room(
        foreign_room_id,
        business_id="hotel",
        client_id="another_client"
    )

    with pytest.raises(ValueError, match="Room does not exist"):
        create_test_task(
            service,
            department_id,
            room_id=foreign_room_id
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 11: BOTH ROOM AND LOCATION
# ------------------------------------------

def test_create_task_rejects_both_room_and_location(
    service,
    department_id,
    room_id,
    location_id,
    repository
):

    with pytest.raises(
        ValueError,
        match="both a room and a location"
    ):
        create_test_task(
            service,
            department_id,
            room_id=room_id,
            location_id=location_id
        )

    assert len(repository.storage) == 0


# ------------------------------------------
# TEST 12: INVALID TENANT IDENTIFIERS
# ------------------------------------------

@pytest.mark.parametrize(
    "business_id, client_id",
    [
        ("", CLIENT_ID),
        (BUSINESS_ID, ""),
        (" ", CLIENT_ID),
        (BUSINESS_ID, " ")
    ]
)
def test_create_task_rejects_invalid_tenant_ids(
    service,
    department_id,
    repository,
    business_id,
    client_id
):

    with pytest.raises(ValueError):
        service.create_task(
            business_id=business_id,
            client_id=client_id,
            department_id=department_id,
            title="Clean guest room",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:test",
            requires_verification=True
        )

    assert len(repository.storage) == 0


@pytest.fixture
def activity_log_service():
    return object()


# @pytest.fixture
# def service(
#     repository,
#     department_service,
#     location_service,
#     room_service,
#     activity_log_service
# ):
#     return OperationalTaskService(
#         repository=repository,
#         department_service=department_service,
#         location_service=location_service,
#         room_service=room_service,
#         activity_log_service=activity_log_service
#     )





def test_get_task(
    service,
    department_id
):

    created_task = create_test_task(
        service,
        department_id
    )

    retrieved_task = service.get_task(
        task_id=created_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )

    assert retrieved_task == created_task


def test_get_task_rejects_wrong_tenant(
    service,
    department_id
):

    created_task = create_test_task(
        service,
        department_id
    )

    with pytest.raises(
        ValueError,
        match="does not exist"
    ):
        service.get_task(
            task_id=created_task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client"
        )


def test_get_task_rejects_nonexistent_task(
    service
):

    with pytest.raises(
        ValueError,
        match="does not exist"
    ):
        service.get_task(
            task_id=uuid4(),
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID
        )


def test_list_tasks(
    service,
    department_id
):

    first_task = create_test_task(
        service,
        department_id
    )

    second_task = create_test_task(
        service,
        department_id
    )

    tasks = service.list_tasks(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )

    assert len(tasks) == 2

    task_ids = {task.task_id for task in tasks}

    assert first_task.task_id in task_ids
    assert second_task.task_id in task_ids


def test_list_tasks_is_tenant_scoped(
    service,
    department_id
):

    create_test_task(
        service,
        department_id
    )

    tasks = service.list_tasks(
        business_id=BUSINESS_ID,
        client_id="another_client"
    )

    assert tasks == []


@pytest.fixture
def activity_repository():
    return InMemoryActivityLogRepository()


@pytest.fixture
def activity_log_service(activity_repository):
    return ActivityLogService(activity_repository)




def test_start_task(
    service,
    department_id,
    repository,
    activity_repository
):

    task = create_test_task(
        service,
        department_id
    )

    started_task = service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id)
    )

    

    assert started_task.status == OperationalTaskStatus.IN_PROGRESS

    assert started_task.task_id == task.task_id

    assert started_task.created_at == task.created_at

    assert started_task.updated_at >= task.updated_at

    assert len(repository.storage) == 1

    assert repository.storage[0] == started_task


    assert len(activities) == 1


def test_start_task_creates_activity_log(
    service,
    department_id,
    activity_repository
):

    task = create_test_task(
        service,
        department_id
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id)
    )

    activity = activities[0]

    assert activity.actor_type == ActivityActorType.SYSTEM
    assert activity.actor_id == "system:test"

    assert activity.action == "status_changed"
    assert activity.category.value == "operational_task"

    assert activity.entity_type == "operational_task"
    assert activity.entity_id == str(task.task_id)

    assert activity.changes == {
        "status": {
            "old": "open",
            "new": "in_progress"
        }
    }


def test_start_task_rejects_already_started_task(
    service,
    department_id,
    repository,
    activity_repository
):

    task = create_test_task(
        service,
        department_id
    )

    service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )

    with pytest.raises(
        ValueError,
        match="Only open tasks can be started"
    ):
        service.start_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test"
        )

    # A rejected transition must not create another activity.
    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id)
    )

    assert len(activities) == 1

    assert len(repository.storage) == 1


def test_start_task_rejects_wrong_tenant(
    service,
    department_id,
    activity_repository
):

    task = create_test_task(
        service,
        department_id
    )

    with pytest.raises(
        ValueError,
        match="does not exist"
    ):
        service.start_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client",
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test"
        )


    activities = activity_repository.list_by_tenant(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )

    assert activities == []

    assert len(activities) == 0


def create_in_progress_task(
    service,
    department_id,
    *,
    requires_verification=False,
):
    task = service.create_task(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=department_id,
        title="Clean guest room",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:test",
        requires_verification=requires_verification,
    )

    return service.start_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
    )



def test_complete_task_success(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    completed_task = service.complete_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
        completion_note="Room cleaning completed",
    )

    assert completed_task.status == OperationalTaskStatus.COMPLETED
    assert completed_task.completed_by_id == "system:test"
    assert completed_task.completion_note == "Room cleaning completed"
    assert completed_task.completed_at is not None



def test_complete_task_rejects_task_requiring_verification(
    service,
    department_id,
    repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    with pytest.raises(
        ValueError,
        match="This task requires verification",
    ):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.IN_PROGRESS


def test_complete_task_rejects_open_task(
    service,
    department_id,
):
    task = create_test_task(
        service,
        department_id,
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress tasks can be completed",
    ):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )


def test_complete_task_rejects_already_completed_task(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    service.complete_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress tasks can be completed",
    ):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )


def test_complete_task_creates_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    service.complete_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
        completion_note="Room cleaning completed",
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    completion_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task completed"
    ]

    assert len(completion_activities) == 1

    activity = completion_activities[0]

    assert activity.action == "status_changed"
    assert activity.changes["status"]["old"] == "in_progress"
    assert activity.changes["status"]["new"] == "completed"
    assert activity.metadata["completion_note"] == "Room cleaning completed"


def test_complete_task_rejection_does_not_create_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    activities_before = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    with pytest.raises(
        ValueError,
        match="This task requires verification",
    ):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    activities_after = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    assert len(activities_after) == len(activities_before)


def test_complete_task_rejects_wrong_tenant(
    service,
    department_id,
    repository,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    with pytest.raises(ValueError):
        service.complete_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client",
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    # Original task must remain IN_PROGRESS.
    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.IN_PROGRESS

    # No completion activity should have been created.
    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    completion_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task completed"
    ]

    assert len(completion_activities) == 0


def test_submit_for_verification_success(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
        completion_note="Room cleaning completed",
    )

    assert submitted_task.status == OperationalTaskStatus.AWAITING_VERIFICATION
    assert submitted_task.completed_by_id == "system:test"
    assert submitted_task.completion_note == "Room cleaning completed"
    assert submitted_task.completed_at is not None
    assert submitted_task.updated_at is not None


def test_submit_for_verification_rejects_task_without_verification(
    service,
    department_id,
    repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    with pytest.raises(
        ValueError,
        match="This task does not require verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.IN_PROGRESS


def test_submit_for_verification_rejects_open_task(
    service,
    department_id,
):
    task = create_test_task(
        service,
        department_id,
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress tasks can be submitted for verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )


def test_submit_for_verification_rejects_already_submitted_task(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
    )

    with pytest.raises(
        ValueError,
        match="Only in-progress tasks can be submitted for verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )


def test_submit_for_verification_creates_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
        completion_note="Cleaning finished",
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    submission_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task submitted for verification"
    ]

    assert len(submission_activities) == 1

    activity = submission_activities[0]

    assert activity.action == "status_changed"
    assert activity.changes["status"]["old"] == "in_progress"
    assert activity.changes["status"]["new"] == "awaiting_verification"
    assert activity.metadata["completion_note"] == "Cleaning finished"


def test_submit_for_verification_rejection_does_not_create_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=False,
    )

    activities_before = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    with pytest.raises(
        ValueError,
        match="This task does not require verification",
    ):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    activities_after = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    assert len(activities_after) == len(activities_before)


def test_submit_for_verification_rejects_wrong_tenant(
    service,
    department_id,
    repository,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    with pytest.raises(ValueError):
        service.submit_for_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client",
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:test",
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.IN_PROGRESS

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    submission_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task submitted for verification"
    ]

    assert len(submission_activities) == 0


def test_verify_task_success(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test",
        completion_note="Room cleaning completed",
    )

    verified_task = service.verify_task(
        task_id=submitted_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        verification_note="Room inspected and approved",
    )

    assert verified_task.status == OperationalTaskStatus.COMPLETED
    assert verified_task.verified_by_id == "system:supervisor"
    assert verified_task.verification_note == "Room inspected and approved"
    assert verified_task.verified_at is not None


def test_verify_task_preserves_completion_metadata(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Cleaning completed",
    )

    verified_task = service.verify_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        verification_note="Inspection passed",
    )

    assert verified_task.completed_by_id == "system:employee"
    assert verified_task.completion_note == "Cleaning completed"
    assert verified_task.completed_at == submitted_task.completed_at

    assert verified_task.verified_by_id == "system:supervisor"
    assert verified_task.verification_note == "Inspection passed"
    assert verified_task.verified_at is not None


def test_verify_task_rejects_open_task(
    service,
    department_id,
):
    task = create_test_task(
        service,
        department_id,
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be verified",
    ):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
        )


def test_verify_task_rejects_in_progress_task(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be verified",
    ):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
        )


def test_verify_task_rejects_already_verified_task(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
    )

    service.verify_task(
        task_id=submitted_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be verified",
    ):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
        )



def test_verify_task_creates_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
    )

    service.verify_task(
        task_id=submitted_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        verification_note="Inspection passed",
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    verification_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task verified and approved"
    ]

    assert len(verification_activities) == 1

    activity = verification_activities[0]

    assert activity.action == "status_changed"
    assert activity.changes["status"]["old"] == "awaiting_verification"
    assert activity.changes["status"]["new"] == "completed"
    assert activity.metadata["verification_note"] == "Inspection passed"
    assert activity.metadata["completed_by_id"] == "system:employee"



def test_verify_task_rejection_does_not_create_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    activities_before = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be verified",
    ):
        service.verify_task(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
        )

    activities_after = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    assert len(activities_after) == len(activities_before)



def test_verify_task_rejects_wrong_tenant(
    service,
    department_id,
    repository,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
    )

    with pytest.raises(ValueError):
        service.verify_task(
            task_id=submitted_task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client",
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.AWAITING_VERIFICATION

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    approval_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task verified and approved"
    ]

    assert len(approval_activities) == 0


def test_reject_verification_success(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Room cleaning completed",
    )

    rejected_task = service.reject_verification(
        task_id=submitted_task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        reason="Bathroom floor was not cleaned properly",
    )

    assert rejected_task.status == OperationalTaskStatus.IN_PROGRESS
    assert rejected_task.updated_at is not None


def test_reject_verification_clears_completion_metadata(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Initial cleaning completed",
    )

    rejected_task = service.reject_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        reason="Bathroom needs additional cleaning",
    )

    assert rejected_task.status == OperationalTaskStatus.IN_PROGRESS

    assert rejected_task.completed_at is None
    assert rejected_task.completed_by_id is None
    assert rejected_task.completion_note is None

    assert rejected_task.verified_at is None
    assert rejected_task.verified_by_id is None
    assert rejected_task.verification_note is None



@pytest.mark.parametrize(
    "reason",
    ["", "   ", "\t"],
)
def test_reject_verification_requires_reason(
    service,
    department_id,
    repository,
    reason,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    submitted_task = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
    )

    with pytest.raises(
        ValueError,
        match="Rejection reason is required",
    ):
        service.reject_verification(
            task_id=submitted_task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
            reason=reason,
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.AWAITING_VERIFICATION


def test_reject_verification_rejects_open_task(
    service,
    department_id,
):
    task = create_test_task(
        service,
        department_id,
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be rejected",
    ):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
            reason="Incomplete work",
        )


def test_reject_verification_rejects_in_progress_task(
    service,
    department_id,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be rejected",
    ):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
            reason="Incomplete work",
        )


def test_reject_verification_creates_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Cleaning completed",
    )

    service.reject_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        reason="Bathroom floor needs additional cleaning",
    )

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    rejection_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task verification rejected"
    ]

    assert len(rejection_activities) == 1

    activity = rejection_activities[0]

    assert activity.action == "verification_rejected"
    assert activity.changes["status"]["old"] == "awaiting_verification"
    assert activity.changes["status"]["new"] == "in_progress"
    assert activity.reason == "Bathroom floor needs additional cleaning"
    assert activity.metadata["completed_by_id"] == "system:employee"
    assert activity.metadata["completion_note"] == "Cleaning completed"


def test_reject_verification_rejection_does_not_create_activity_log(
    service,
    department_id,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    activities_before = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    with pytest.raises(
        ValueError,
        match="Only tasks awaiting verification can be rejected",
    ):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
            reason="Incomplete work",
        )

    activities_after = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    assert len(activities_after) == len(activities_before)


def test_reject_verification_rejects_wrong_tenant(
    service,
    department_id,
    repository,
    activity_repository,
):
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
    )

    with pytest.raises(ValueError):
        service.reject_verification(
            task_id=task.task_id,
            business_id=BUSINESS_ID,
            client_id="another_client",
            actor_type=ActivityActorType.SYSTEM,
            actor_id="system:supervisor",
            reason="Incomplete work",
        )

    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.AWAITING_VERIFICATION

    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    rejection_activities = [
        activity
        for activity in activities
        if activity.description == "Operational task verification rejected"
    ]

    assert len(rejection_activities) == 0


def test_task_rejection_resubmission_and_approval_cycle(
    service,
    department_id,
    repository,
    activity_repository,
):
    # 1. Create and start the task.
    task = create_in_progress_task(
        service,
        department_id,
        requires_verification=True,
    )

    assert task.status == OperationalTaskStatus.IN_PROGRESS

    # 2. First submission.
    first_submission = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Initial cleaning completed",
    )

    assert first_submission.status == OperationalTaskStatus.AWAITING_VERIFICATION
    assert first_submission.completed_by_id == "system:employee"
    assert first_submission.completion_note == "Initial cleaning completed"

    first_completed_at = first_submission.completed_at

    # 3. Supervisor rejects the first submission.
    rejected_task = service.reject_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        reason="Bathroom floor needs additional cleaning",
    )

    assert rejected_task.status == OperationalTaskStatus.IN_PROGRESS

    # Completion metadata is cleared after rejection.
    assert rejected_task.completed_at is None
    assert rejected_task.completed_by_id is None
    assert rejected_task.completion_note is None

    # 4. Employee corrects the work and submits again.
    second_submission = service.submit_for_verification(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:employee",
        completion_note="Bathroom floor cleaned again",
    )

    assert second_submission.status == OperationalTaskStatus.AWAITING_VERIFICATION
    assert second_submission.completed_by_id == "system:employee"
    assert second_submission.completion_note == "Bathroom floor cleaned again"

    assert second_submission.completed_at is not None

    # 5. Supervisor approves the second submission.
    verified_task = service.verify_task(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:supervisor",
        verification_note="Inspection passed",
    )

    assert verified_task.status == OperationalTaskStatus.COMPLETED

    assert verified_task.completed_by_id == "system:employee"
    assert verified_task.completion_note == "Bathroom floor cleaned again"

    assert verified_task.verified_by_id == "system:supervisor"
    assert verified_task.verification_note == "Inspection passed"
    assert verified_task.completed_at is not None
    assert verified_task.verified_at is not None

    # 6. Verify the final persisted state.
    saved_task = repository.get_by_id(
        task_id=task.task_id,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
    )

    assert saved_task.status == OperationalTaskStatus.COMPLETED

    # 7. Verify the complete audit history.
    activities = activity_repository.list_by_entity(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        entity_type="operational_task",
        entity_id=str(task.task_id),
    )

    descriptions = [activity.description for activity in activities]

    assert descriptions.count("Operational task started") == 1
    assert descriptions.count(
        "Operational task submitted for verification"
    ) == 2
    assert descriptions.count(
        "Operational task verification rejected"
    ) == 1
    assert descriptions.count(
        "Operational task verified and approved"
    ) == 1