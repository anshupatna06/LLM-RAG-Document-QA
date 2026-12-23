
import pytest
from uuid import uuid4
from datetime import datetime, timezone

from agent.departments import (
    DepartmentService,
    InMemoryDepartmentRepository,
)

from agent.task_schedule_service import TaskScheduleService
from agent.task_schedules import ScheduleFrequency
from agent.task_schedule_repository import InMemoryTaskScheduleRepository
from datetime import date, time
from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.location_authorization_policy import LocationAuthorizationPolicy
from agent.room_authorization_policy import RoomAuthorizationPolicy
from agent.service_request_authorization_policy import ServiceRequestAuthorizationPolicy
from agent.task_schedule_occurrence_authorization_policy import TaskScheduleOccurrenceAuthorizationPolicy

from agent.locations import (
    LocationService,
    InMemoryLocationRepository,
    LocationType,
)

from agent.rooms import (
    RoomService,
    InMemoryRoomRepository,
    RoomCreate,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
)

from agent.operational_tasks import (
    OperationalTaskService,
    InMemoryOperationalTaskRepository,
    TaskSourceType,
    OperationalTaskStatus,
)

from agent.activity_logs import ActivityActorType
from agent.activity_log_service import ActivityLogService
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.service_requests import InMemoryServiceRequestRecordRepository, ServiceRequestService
from agent.task_schedule_occurrence_service import TaskScheduleOccurrenceService
from agent.task_schedule_occurrence_repository import InMemoryTaskScheduleOccurrenceRepository
from unittest.mock import Mock
from agent.actor_context import ActorContext
from agent.scheduler_capability import SchedulerCapability

@pytest.fixture
def authorization_policy():
    return Mock()
# ------------------------------------------
# TENANT CONFIGURATION
# ------------------------------------------

BUSINESS_ID = "hotel"
CLIENT_ID = "gardenia"

OTHER_CLIENT_ID = "another_hotel"


# ------------------------------------------
# FIXTURES
# ------------------------------------------

@pytest.fixture
def repositories():

    return {
        "departments": InMemoryDepartmentRepository(),
        "locations": InMemoryLocationRepository(),
        "rooms": InMemoryRoomRepository(),
        "tasks": InMemoryOperationalTaskRepository(),
        "activity": InMemoryActivityLogRepository(),
        "occurrences": InMemoryTaskScheduleOccurrenceRepository(),
        "schedules": InMemoryTaskScheduleRepository(),
    }


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.SYSTEM,
        actor_id="system:test"
    )


@pytest.fixture
def department_authorization_policy():
    return Mock(spec=DepartmentAuthorizationPolicy)



@pytest.fixture
def location_authorization_policy():
    return Mock(spec=LocationAuthorizationPolicy)



@pytest.fixture
def room_authorization_policy():
    return Mock(spec=RoomAuthorizationPolicy)



@pytest.fixture
def service_authorization_policy():
    return Mock(spec=ServiceRequestAuthorizationPolicy)



@pytest.fixture
def task_schedule_occurrence_authorization_policy():
    return Mock(spec=TaskScheduleOccurrenceAuthorizationPolicy)



@pytest.fixture
def scheduler_capability():
    return SchedulerCapability()



@pytest.fixture
def fixed_now():
    return datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def clock(fixed_now):
    return Mock(return_value=fixed_now)

@pytest.fixture
def services(repositories, authorization_policy, actor_context, department_authorization_policy, location_authorization_policy, room_authorization_policy, service_authorization_policy, scheduler_capability, task_schedule_occurrence_authorization_policy, clock):

    activity_log_service = ActivityLogService(
        repositories["activity"]
    )

    department_service = DepartmentService(
        repositories["departments"],
        activity_log_service,
        department_authorization_policy=department_authorization_policy
    )

    location_service = LocationService(
        repositories["locations"],
        activity_log_service,
        authorization_policy=location_authorization_policy
    )

    room_service = RoomService(
        repositories["rooms"],
        location_service,
        activity_log_service,
        authorization_policy=room_authorization_policy
    )

    

    # ServiceRequest dependencies
    request_repository = InMemoryServiceRequestRecordRepository()

    request_service = ServiceRequestService(
        room_service,
        location_service,
        request_repository,
        activity_log_service,
        authorization_policy=service_authorization_policy
    )

    room = room_service.create_room(
        data=RoomCreate(
            room_number="305",
            occupancy_status=OccupancyStatus.OCCUPIED,
            housekeeping_status=HousekeepingStatus.READY,
            availability_status=RoomAvailabilityStatus.AVAILABLE
            
        ),
        business_id="hotel",
        client_id="taj",
        actor_context=actor_context
    )

    department = department_service.create_department(
        business_id="hotel",
        client_id="taj",
        name="Housekeeping",
        code="HOUSEKEEPING",
        actor_context=actor_context
    )

    occurrence_service = TaskScheduleOccurrenceService(
        repositories["occurrences"],
        activity_log_service,
        scheduler_capability=scheduler_capability,
        authorization_policy=task_schedule_occurrence_authorization_policy,
        clock=clock
    )

    schedule_service = TaskScheduleService(
        repository=repositories["schedules"],
        department_service=department_service,
        room_service=room_service,
        location_service=location_service,
        activity_log_service=activity_log_service
    )

    schedule = schedule_service.create_schedule(
        business_id="hotel",
        client_id="taj",
        name="Daily housekeeping inspection",
        department_id=department.department_id,
        frequency=ScheduleFrequency.DAILY,
        run_at=time(10, 0),
        timezone="Asia/Kolkata",
        start_date=date(2026, 12, 5),
        #created_by_id="system:development",
        actor_context=actor_context,
        requires_verification=True,
    )

    # OperationalTask dependencies
    task_service = OperationalTaskService(
        repository=repositories["tasks"],
        department_service=department_service,
        location_service=location_service,
        room_service=room_service,
        request_service=request_service,
        occurrence_service=occurrence_service,
        activity_log_service=activity_log_service,
        authorization_policy=authorization_policy
    )


    return {
        "departments": department_service,
        "department":department,
        "locations": location_service,
        "rooms": room_service,
        "room":room,
        "other_department": department,
        "task_repository":repositories["tasks"],
        "occurrence_service": occurrence_service,
        "occurrence_repository": repositories["occurrences"],
        "activity": activity_log_service,
        "tasks": task_service,
        "schedules": schedule,
        "schedule_service": schedule_service,
        "schedule_repository": repositories["schedules"],
        "request_service": request_service,
        "request_repository": request_repository,
    }




# ------------------------------------------
# DOMAIN RECORD FIXTURES
# ------------------------------------------

@pytest.fixture
def department(services):

    return services["departments"].create_department(
        name="Housekeeping",
        code="HK",
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )


@pytest.fixture
def location(services):

    return services["locations"].create_location(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        name="First Floor",
        location_type=LocationType.FLOOR
    )


@pytest.fixture
def room(services, location):

    room_data = RoomCreate(
        room_number="101",
        location_id=location.location_id,
        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.CLEANED,
        availability_status=RoomAvailabilityStatus.AVAILABLE
    )

    return services["rooms"].create_room(
        data=room_data,
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID
    )


# ------------------------------------------
# TASK CREATION HELPER
# ------------------------------------------

def create_task(
    services,
    department,
    **kwargs
):

    return services["tasks"].create_task(
        business_id=BUSINESS_ID,
        client_id=CLIENT_ID,
        department_id=department.department_id,
        title="Clean guest room",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:integration-test",
        requires_verification=True,
        **kwargs
    )





def test_create_department_level_task(
    services,
    department,
    repositories
):

    task = create_task(services, department)

    assert task.department_id == department.department_id
    assert task.room_id is None
    assert task.location_id is None
    assert task.status == OperationalTaskStatus.OPEN

    assert len(repositories["tasks"].storage) == 1


def test_create_task_with_real_room(
    services,
    department,
    room,
    repositories
):

    task = create_task(
        services,
        department,
        room_id=room.room_id
    )

    assert task.room_id == room.room_id
    assert task.location_id is None

    assert len(repositories["tasks"].storage) == 1


def test_create_task_with_real_location(
    services,
    department,
    location,
    repositories
):

    task = create_task(
        services,
        department,
        location_id=location.location_id
    )

    assert task.location_id == location.location_id
    assert task.room_id is None

    assert len(repositories["tasks"].storage) == 1


def test_room_and_location_are_independent_task_targets(
    services,
    department,
    room,
    location
):

    # The room itself belongs to the location.
    assert room.location_id == location.location_id

    # But the task targets the room only.
    task = create_task(
        services,
        department,
        room_id=room.room_id
    )

    assert task.room_id == room.room_id
    assert task.location_id is None




def test_reject_inactive_department(
    services,
    department,
    repositories
):

    services["departments"].deactivate_department(
        department.department_id,
        BUSINESS_ID,
        CLIENT_ID
    )

    with pytest.raises(ValueError, match="Inactive departments"):
        create_task(services, department)

    assert repositories["tasks"].storage == []


def test_reject_inactive_location(
    services,
    department,
    location,
    repositories
):

    services["locations"].deactivate_location(
        location.location_id,
        BUSINESS_ID,
        CLIENT_ID
    )

    with pytest.raises(ValueError, match="Inactive locations"):
        create_task(
            services,
            department,
            location_id=location.location_id
        )

    assert repositories["tasks"].storage == []


def test_reject_nonexistent_department(
    services,
    repositories
):

    from uuid import uuid4

    with pytest.raises(ValueError, match="Department not found"):
        services["tasks"].create_task(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            department_id=uuid4(),
            title="Clean guest room",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:test",
            requires_verification=True
        )

    assert repositories["tasks"].storage == []


def test_reject_nonexistent_room(
    services,
    department,
    repositories
):

    from uuid import uuid4

    with pytest.raises(ValueError, match="Room does not exist"):
        create_task(
            services,
            department,
            room_id=uuid4()
        )

    assert repositories["tasks"].storage == []


def test_reject_nonexistent_location(
    services,
    department,
    repositories
):

    from uuid import uuid4

    with pytest.raises(ValueError, match="Location does not exist"):
        create_task(
            services,
            department,
            location_id=uuid4()
        )

    assert repositories["tasks"].storage == []




def test_reject_department_from_another_tenant(
    services,
    repositories
):

    foreign_department = services["departments"].create_department(
        name="Housekeeping",
        code="HK",
        business_id=BUSINESS_ID,
        client_id=OTHER_CLIENT_ID
    )

    with pytest.raises(ValueError, match="Department not found"):
        services["tasks"].create_task(
            business_id=BUSINESS_ID,
            client_id=CLIENT_ID,
            department_id=foreign_department.department_id,
            title="Clean guest room",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:test",
            requires_verification=True
        )

    assert repositories["tasks"].storage == []


def test_reject_location_from_another_tenant(
    services,
    department,
    repositories
):

    foreign_location = services["locations"].create_location(
        business_id=BUSINESS_ID,
        client_id=OTHER_CLIENT_ID,
        name="First Floor",
        location_type=LocationType.FLOOR
    )

    with pytest.raises(ValueError, match="does not exist"):
        create_task(
            services,
            department,
            location_id=foreign_location.location_id
        )

    assert repositories["tasks"].storage == []


def test_reject_room_from_another_tenant(
    services,
    department,
    repositories
):

    foreign_room_data = RoomCreate(
        room_number="201",
        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.CLEANED,
        availability_status=RoomAvailabilityStatus.AVAILABLE
    )

    foreign_room = services["rooms"].create_room(
        data=foreign_room_data,
        business_id=BUSINESS_ID,
        client_id=OTHER_CLIENT_ID
    )

    with pytest.raises(ValueError, match="Room does not exist"):
        create_task(
            services,
            department,
            room_id=foreign_room.room_id
        )

    assert repositories["tasks"].storage == []


def test_create_task_with_valid_service_request(services):

    task_service = services["tasks"]
    request_service = services["request_service"]
    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    task = task_service.create_task(
        business_id="hotel",
        client_id="taj",
        department_id=services["department"].department_id,
        title="Deliver extra towels",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:development",
        requires_verification=False,
        room_id=services["room"].room_id,
        source_type=TaskSourceType.SERVICE_REQUEST,
        source_service_request_id=request.request_id
    )

    assert task.source_type == TaskSourceType.SERVICE_REQUEST
    assert task.source_service_request_id == request.request_id

    stored_tasks = services["request_repository"].list_by_tenant(
        "hotel",
        "taj"
    )

    assert len(stored_tasks) == 1



def test_create_task_with_missing_service_request(services):

    task_service = services["tasks"]

    with pytest.raises(ValueError):
        task_service.create_task(
            business_id="hotel",
            client_id="taj",
            department_id=services["department"].department_id,
            title="Deliver extra towels",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:development",
            requires_verification=False,
            room_id=services["room"].room_id,
            source_type=TaskSourceType.SERVICE_REQUEST,
            source_service_request_id=uuid4()
        )

    stored_tasks = services["task_repository"].list_by_tenant(
        "hotel",
        "taj"
    )

    assert len(stored_tasks) == 0


def test_create_task_with_cross_tenant_service_request(services):

    task_service = services["tasks"]
    request_service = services["request_service"]

    request = request_service.create_domain_request(
        room_number="305",
        request_type="extra_towels",
        business_id="hotel",
        client_id="taj"
    )

    with pytest.raises(ValueError):
        task_service.create_task(
            business_id="hotel",
            client_id="another_client",
            department_id=services["other_department"].department_id,
            title="Deliver extra towels",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:development",
            requires_verification=False,
            source_type=TaskSourceType.SERVICE_REQUEST,
            source_service_request_id=request.request_id
        )

    assert len(
        services["request_repository"].list_by_tenant(
            "hotel",
            "another_client"
        )
    ) == 0



def test_create_task_with_valid_schedule_occurrence(services):

    task_service = services["task_service"]
    occurrence = services["occurrence"]

    task = task_service.create_task(
        business_id="hotel",
        client_id="taj",
        department_id=services["department"].department_id,
        title="Daily housekeeping inspection",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:development",
        requires_verification=True,
        source_type=TaskSourceType.TASK_SCHEDULE,
        source_task_schedule_id=occurrence.schedule_id,
        source_schedule_occurrence_id=occurrence.occurrence_id
    )

    assert task.source_type == TaskSourceType.TASK_SCHEDULE
    assert task.source_task_schedule_id == occurrence.schedule_id
    assert task.source_schedule_occurrence_id == occurrence.occurrence_id



def test_create_task_with_missing_schedule_occurrence_id(services):

    task_service = services["tasks"]

    with pytest.raises(ValueError):
        task_service.create_task(
            business_id="hotel",
            client_id="taj",
            department_id=services["department"].department_id,
            title="Daily housekeeping inspection",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:development",
            requires_verification=True,
            source_type=TaskSourceType.TASK_SCHEDULE,
            source_task_schedule_id=services["schedules"].schedule_id,
            source_schedule_occurrence_id=None
        )

    assert len(
        services["task_repository"].list_by_tenant("hotel", "taj")
    ) == 0


def test_create_task_with_missing_occurrence(services):

    task_service = services["tasks"]

    with pytest.raises(ValueError):
        task_service.create_task(
            business_id="hotel",
            client_id="taj",
            department_id=services["department"].department_id,
            title="Daily housekeeping inspection",
            created_by_type=ActivityActorType.SYSTEM,
            created_by_id="system:development",
            requires_verification=True,
            source_type=TaskSourceType.TASK_SCHEDULE,
            source_task_schedule_id=services["schedules"].schedule_id,
            source_schedule_occurrence_id=uuid4()
        )

    assert len(
        services["task_repository"].list_by_tenant("hotel", "taj")
    ) == 0



def create_test_occurrence(
    services,
    *,
    business_id="hotel",
    client_id="taj",
    schedule_id=None,
    scheduled_for=None,
):
    return services["occurrence_service"].create_occurrence(
        business_id=business_id,
        client_id=client_id,
        schedule_id=schedule_id or uuid4(),
        scheduled_for=scheduled_for or datetime(
            2026, 12, 5, 10, 0, tzinfo=timezone.utc
        ),
    )


def valid_scheduled_task_data(
    *,
    department_id,
    schedule_id,
    occurrence_id,
    business_id="hotel",
    client_id="taj",
):
    return {
        "business_id": business_id,
        "client_id": client_id,
        "department_id": department_id,
        "title": "Clean room 305",
        "created_by_type": ActivityActorType.SYSTEM,
        "created_by_id": "system:development",
        "requires_verification": True,
        "source_type": TaskSourceType.TASK_SCHEDULE,
        "source_task_schedule_id": schedule_id,
        "source_schedule_occurrence_id": occurrence_id,
    }


def scheduled_task_data(
    services,
    *,
    schedule_id,
    occurrence_id,
    business_id="hotel",
    client_id="taj",
):
    return {
        "business_id": business_id,
        "client_id": client_id,
        "department_id": services["department"].department_id,
        "title": "Clean room 305",
        "created_by_type": ActivityActorType.SYSTEM,
        "created_by_id": "system:development",
        "requires_verification": True,
        "source_type": TaskSourceType.TASK_SCHEDULE,
        "source_task_schedule_id": schedule_id,
        "source_schedule_occurrence_id": occurrence_id,
    }



def test_create_task_with_valid_schedule_occurrence(services):
    schedule_id = uuid4()

    occurrence = create_test_occurrence(
        services,
        schedule_id=schedule_id,
    )

    task = services["tasks"].create_task(
        **scheduled_task_data(
            services,
            schedule_id=schedule_id,
            occurrence_id=occurrence.occurrence_id,
        )
    )

    assert task.source_type == TaskSourceType.TASK_SCHEDULE
    assert task.source_task_schedule_id == schedule_id
    assert task.source_schedule_occurrence_id == occurrence.occurrence_id
    assert task.status == OperationalTaskStatus.OPEN

    stored_task = services["task_repository"].get_by_id(
        task.task_id,
        "hotel",
        "taj",
    )

    assert stored_task == task



def test_create_scheduled_task_without_occurrence_id_fails(services):
    schedule_id = uuid4()

    data = scheduled_task_data(
        services,
        schedule_id=schedule_id,
        occurrence_id=None,
    )

    with pytest.raises(ValueError):
        services["tasks"].create_task(**data)

    assert services["task_repository"].list_by_tenant(
        "hotel",
        "taj",
    ) == []



def test_create_task_with_nonexistent_occurrence_fails(services):
    data = scheduled_task_data(
        services,
        schedule_id=uuid4(),
        occurrence_id=uuid4(),
    )

    with pytest.raises(ValueError):
        services["tasks"].create_task(**data)

    assert services["task_repository"].list_by_tenant(
        "hotel",
        "taj",
    ) == []



def test_create_task_with_cross_tenant_occurrence_fails(services):
    schedule_id = uuid4()

    occurrence = create_test_occurrence(
        services,
        business_id="hotel",
        client_id="other_client",
        schedule_id=schedule_id,
    )

    data = scheduled_task_data(
        services,
        schedule_id=schedule_id,
        occurrence_id=occurrence.occurrence_id,
        business_id="hotel",
        client_id="taj",
    )

    with pytest.raises(ValueError):
        services["tasks"].create_task(**data)

    assert services["task_repository"].list_by_tenant(
        "hotel",
        "taj",
    ) == []



def test_create_task_with_occurrence_from_different_schedule_fails(services):
    occurrence_schedule_id = uuid4()
    task_schedule_id = uuid4()

    occurrence = create_test_occurrence(
        services,
        schedule_id=occurrence_schedule_id,
    )

    data = scheduled_task_data(
        services,
        schedule_id=task_schedule_id,
        occurrence_id=occurrence.occurrence_id,
    )

    with pytest.raises(ValueError):
        services["tasks"].create_task(**data)

    assert services["task_repository"].list_by_tenant(
        "hotel",
        "taj",
    ) == []


def test_cannot_create_two_tasks_for_same_occurrence(services):
    schedule_id = uuid4()

    occurrence = create_test_occurrence(
        services,
        schedule_id=schedule_id,
    )

    data = scheduled_task_data(
        services,
        schedule_id=schedule_id,
        occurrence_id=occurrence.occurrence_id,
    )

    first_task = services["tasks"].create_task(**data)

    with pytest.raises(ValueError):
        services["tasks"].create_task(**data)

    stored_tasks = services["task_repository"].list_by_tenant(
        "hotel",
        "taj",
    )

    assert len(stored_tasks) == 1
    assert stored_tasks[0].task_id == first_task.task_id



def test_create_manual_task_without_schedule_occurrence(services):
    task = services["tasks"].create_task(
        business_id="hotel",
        client_id="taj",
        department_id=services["department"].department_id,
        title="Inspect room 305",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:development",
        requires_verification=False,
        source_type=TaskSourceType.MANUAL,
    )

    assert task.source_type == TaskSourceType.MANUAL
    assert task.source_task_schedule_id is None
    assert task.source_schedule_occurrence_id is None


def test_create_service_request_task_without_schedule_occurrence(services):
    request = services["request_service"].create_domain_request(
        room_number="305",
        request_type="TOWEL_REQUEST",
        business_id="hotel",
        client_id="taj",
    )

    task = services["tasks"].create_task(
        business_id="hotel",
        client_id="taj",
        department_id=services["department"].department_id,
        title="Deliver towels to room 305",
        created_by_type=ActivityActorType.SYSTEM,
        created_by_id="system:development",
        requires_verification=False,
        source_type=TaskSourceType.SERVICE_REQUEST,
        source_service_request_id=request.request_id,
    )

    assert task.source_type == TaskSourceType.SERVICE_REQUEST
    assert task.source_service_request_id == request.request_id
    assert task.source_task_schedule_id is None
    assert task.source_schedule_occurrence_id is None


# def _validate_source_schedule_occurrence(
#     self,
#     *,
#     source_type,
#     source_task_schedule_id,
#     source_schedule_occurrence_id,
#     business_id,
#     client_id,
# ):
#     if source_type == TaskSourceType.TASK_SCHEDULE:

#         if source_task_schedule_id is None:
#             raise ValueError(
#                 "Schedule ID is required for TASK_SCHEDULE tasks"
#             )

#         if source_schedule_occurrence_id is None:
#             raise ValueError(
#                 "Schedule occurrence ID is required for TASK_SCHEDULE tasks"
#             )

#         occurrence = self.occurrence_service.get_occurrence(
#             occurrence_id=source_schedule_occurrence_id,
#             business_id=business_id,
#             client_id=client_id,
#         )

#         if occurrence.schedule_id != source_task_schedule_id:
#             raise ValueError(
#                 "Schedule occurrence does not belong to the specified schedule"
#             )

#     elif (
#         source_task_schedule_id is not None
#         or source_schedule_occurrence_id is not None
#     ):
#         raise ValueError(
#             "Schedule references are only allowed for TASK_SCHEDULE tasks"
#         )