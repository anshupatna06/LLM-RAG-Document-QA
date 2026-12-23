
from uuid import uuid4
# # import pytest
# # from pydantic import ValidationError

# # from agent.rooms import (
# #     RoomCreate,
# #     RoomService,
# #     RoomRecord,
# #     OccupancyStatus,
# #     HousekeepingStatus,
# #     RoomAvailabilityStatus,
# #     InMemoryRoomRepository,
# # )
# from agent.staff import StaffRole

# # from agent.activity_logs import (
# #     ActivityActorType,
# #     ActivityCategory,
# # )
# # from agent.activity_log_repository import (
# #     InMemoryActivityLogRepository,
# # )
# # from agent.activity_log_service import ActivityLogService
# # from agent.actor_context import ActorContext
# # from agent.locations import InMemoryLocationRepository, LocationService
# # from agent.location_authorization_policy import LocationAuthorizationPolicy
# # from unittest.mock import Mock
# # from agent.authorization_service import AuthorizationService
# # from unittest.mock import Mock
# # from agent.staff_service import StaffService  
# # from agent.tenant_membership_service import TenantMembershipService

# # @pytest.fixture
# # def staff_service():
# #     return Mock(spec=StaffService)

# # @pytest.fixture
# # def authorization_service():
# #     return Mock(spec=AuthorizationService)


# # @pytest.fixture
# # def staff_service():
# #     return Mock(spec=StaffService)


# # @pytest.fixture
# # def location_repository():
# #     return Mock()


# # @pytest.fixture
# # def tenant_membership_service():
# #     return Mock(spec=TenantMembershipService)



# # @pytest.fixture
# # def location_authorization_policy(
# #     authorization_service,
# #     staff_service,
# #     tenant_membership_service,
# #     location_repository
# # ):
# #     return LocationAuthorizationPolicy(
# #         authorization_service=authorization_service,
# #         staff_service=staff_service, 
# #         tenant_membership_service=tenant_membership_service,
# #         location_repository=location_repository
# #     )

# # @pytest.fixture
# # def room_authorization_policy():
# #     return Mock()



# # @pytest.fixture
# # def create_service(
# #     staff_service,
# #     location_authorization_policy,
# #     room_authorization_policy,
# #     location_repository,
# # ):
    
# #     def _create_service(location_authorization_policy, room_authorization_policy):

# #         repository = InMemoryRoomRepository([])

# #         activity_log_repository = InMemoryActivityLogRepository()
# #         activity_log_service = ActivityLogService(activity_log_repository)

# #         location_repository = InMemoryLocationRepository()
# #         location_service = LocationService(
# #             location_repository,
# #             activity_log_service,
# #             location_authorization_policy=location_authorization_policy
# #         )

# #         service = RoomService(
# #             repository,
# #             location_service,
# #             activity_log_service,
# #             room_authorization_policy=room_authorization_policy
# #         )

# #         return (
# #             service,
# #             repository,
# #             activity_log_repository,
# #             location_service
# #         )


# # @pytest.fixture
# # def actor_context():
# #     return ActorContext(
# #         actor_type=ActivityActorType.SYSTEM,
# #         actor_id="system:test"
# #     )

# # def create_actor_context():

# #     return ActorContext(
# #         actor_type=ActivityActorType.STAFF,
# #         actor_id="staff_001",
# #         staff_id="staff_001"
# #     )


# def create_room_input(room_number="305"):

#     return RoomCreate(
#         room_number=room_number,
#         occupancy_status=OccupancyStatus.VACANT,
#         housekeeping_status=HousekeepingStatus.DIRTY,
#         availability_status=RoomAvailabilityStatus.AVAILABLE
#     )

# # def test_create_room(create_service):

# #     (
# #         service,
# #         repository,
# #         activity_log_repository,
# #         location_service
# #     ) = create_service()

# #     data = create_room_input()
# #     actor_context = create_actor_context()

# #     room = service.create_room(
# #         data,
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     assert isinstance(room, RoomRecord)
# #     assert room.room_number == "305"

# #     assert len(activity_log_repository._records) == 1

# #     activity = activity_log_repository._records[0]

# #     assert activity.action == "room_created"
# #     assert activity.category == ActivityCategory.ROOM
# #     assert activity.entity_type == "room"
# #     assert activity.entity_id == str(room.room_id)

# #     # Verify actor identity
# #     assert activity.actor_type == actor_context.actor_type
# #     assert activity.actor_id == actor_context.actor_id
# #     assert activity.staff_id == actor_context.staff_id

# #     print("PASS: Room created and activity logged successfully")


# # def test_room_id_generated(actor_context, create_service):

# #     service, _,_,_ = create_service()

# #     room = service.create_room(
# #         create_room_input(),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     assert room.room_id is not None

# #     print("PASS: Room ID generated by service")


# # def test_tenant_context(actor_context):

# #     service, _ ,_,_= create_service()

# #     room = service.create_room(
# #         create_room_input(),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     assert room.business_id == "hotel"
# #     assert room.client_id == "gardenia"

# #     print("PASS: Tenant context assigned by service")


# # def test_duplicate_room_rejected(actor_context):

# #     service, _ ,_,_= create_service()

# #     service.create_room(
# #         create_room_input(),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     try:
# #         service.create_room(
# #             create_room_input(),
# #             "hotel",
# #             "gardenia",
# #             actor_context=actor_context
# #         )

# #         raise AssertionError("Expected duplicate room failure")

# #     except ValueError:
# #         print("PASS: Duplicate room rejected by service")


# # def test_get_room_by_number(actor_context):

# #     service, _,_,_ = create_service()

# #     service.create_room(
# #         create_room_input(),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     room = service.get_room_by_number(
# #         "305",
# #         "hotel",
# #         "gardenia"
# #     )

# #     assert room is not None

# #     print("PASS: Room lookup through service")


# # def test_list_rooms(actor_context):

# #     service, _ ,_,_= create_service()

# #     service.create_room(
# #         create_room_input("305"),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     service.create_room(
# #         create_room_input("306"),
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     rooms = service.list_rooms(
# #         "hotel",
# #         "gardenia"
# #     )

# #     assert len(rooms) == 2

# #     print("PASS: Room listing through service")


# # def test_out_of_order_room(actor_context):

# #     service, _, _, _ = create_service()

# #     data = RoomCreate(
# #         room_number="401",
# #         occupancy_status=OccupancyStatus.VACANT,
# #         housekeeping_status=HousekeepingStatus.DIRTY,
# #         availability_status=RoomAvailabilityStatus.OUT_OF_ORDER,
# #         out_of_order_reason="AC maintenance"
# #     )

# #     room = service.create_room(
# #         data,
# #         "hotel",
# #         "gardenia",
# #         actor_context=actor_context
# #     )

# #     assert room.out_of_order_since is not None
# #     assert room.out_of_order_reason == "AC maintenance"
# #     assert room.availability_status == RoomAvailabilityStatus.OUT_OF_ORDER

# #     print("PASS: Out-of-order room created with timestamp")

# # if __name__ == "__main__":

# #     test_create_room()
# #     test_room_id_generated()
# #     test_tenant_context()
# #     test_duplicate_room_rejected()
# #     test_get_room_by_number()
# #     test_list_rooms()
# #     test_out_of_order_room()

# #     print("\nAll Room service tests completed.")


# from uuid import uuid4
# from unittest.mock import Mock

# import pytest

# from agent.rooms import (
#     RoomCreate,
#     RoomService,
#     RoomRecord,
#     OccupancyStatus,
#     HousekeepingStatus,
#     RoomAvailabilityStatus,
#     InMemoryRoomRepository,
# )

# from agent.activity_logs import (
#     ActivityActorType,
#     ActivityCategory,
# )
# from agent.activity_log_repository import InMemoryActivityLogRepository
# from agent.activity_log_service import ActivityLogService
# from agent.actor_context import ActorContext
# from agent.locations import InMemoryLocationRepository, LocationService
# from agent.location_authorization_policy import LocationAuthorizationPolicy
# from agent.room_authorization_policy import RoomAuthorizationPolicy
# from agent.authorization_service import AuthorizationService
# from agent.staff_service import StaffService
# from agent.tenant_membership_service import TenantMembershipService



# @pytest.fixture
# def authorization_service():
#     return Mock(spec=AuthorizationService)


# @pytest.fixture
# def staff_service():
#     return Mock(spec=StaffService)


# @pytest.fixture
# def tenant_membership_service():
#     return Mock(spec=TenantMembershipService)


# @pytest.fixture
# def location_repository():
#     return InMemoryLocationRepository()


# @pytest.fixture
# def room_repository():
#     return InMemoryRoomRepository([])


# @pytest.fixture
# def location_authorization_policy(
#     authorization_service,
#     staff_service,
#     tenant_membership_service,
#     location_repository,
# ):
#     return LocationAuthorizationPolicy(
#         authorization_service=authorization_service,
#         staff_service=staff_service,
#         tenant_membership_service=tenant_membership_service,
#         location_repository=location_repository,
#     )


# @pytest.fixture
# def room_authorization_policy(
#     authorization_service,
#     staff_service,
#     tenant_membership_service,
#     room_repository,
# ):
#     return RoomAuthorizationPolicy(
#         authorization_service=authorization_service,
#         staff_service=staff_service,
#         tenant_membership_service=tenant_membership_service,
#         room_repository=room_repository,
#     )


# @pytest.fixture
# def create_service(
#     room_repository,
#     location_repository,
#     location_authorization_policy,
#     room_authorization_policy,
# ):
#     def _create_service():
#         activity_log_repository = InMemoryActivityLogRepository()
#         activity_log_service = ActivityLogService(activity_log_repository)

#         location_service = LocationService(
#             location_repository,
#             activity_log_service,
#             location_authorization_policy=location_authorization_policy,
#         )

#         service = RoomService(
#             room_repository,
#             location_service,
#             activity_log_service,
#             room_authorization_policy=room_authorization_policy,
#         )

#         return (
#             service,
#             room_repository,
#             activity_log_repository,
#             location_service,
#         )

#     return _create_service



# @pytest.fixture
# def actor_context():
#     return ActorContext(
#         actor_type=ActivityActorType.STAFF,
#         actor_id="staff_001",
#         user_id="user_001",
#         staff_id="staff_001",
#         business_id="hotel",
#         client_id="gardenia",
#         staff_role=StaffRole.FRONT_OFFICE_MANAGER,
#     )



# def test_create_room(create_service, actor_context):
#     (
#         service,
#         repository,
#         activity_log_repository,
#         location_service,
#     ) = create_service()

#     data = create_room_input()

#     room = service.create_room(
#         data,
#         "hotel",
#         "gardenia",
#         actor_context=actor_context,
#     )

#     assert isinstance(room, RoomRecord)
#     assert room.room_number == "305"

#     assert len(activity_log_repository._records) == 1

#     activity = activity_log_repository._records[0]

#     assert activity.action == "room_created"
#     assert activity.category == ActivityCategory.ROOM
#     assert activity.entity_type == "room"
#     assert activity.entity_id == str(room.room_id)

#     assert activity.actor_type == actor_context.actor_type
#     assert activity.actor_id == actor_context.actor_id
#     assert activity.staff_id == actor_context.staff_id



# def test_room_id_generated(create_service, actor_context):
#     service, _, _, _ = create_service()


# def test_tenant_context(create_service, actor_context):
#     service, _, _, _ = create_service()


# def test_duplicate_room_rejected(create_service, actor_context):
#     service, _, _, _ = create_service()


from unittest.mock import Mock
import pytest

from agent.rooms import (
    RoomCreate,
    RoomService,
    RoomRecord,
    OccupancyStatus,
    HousekeepingStatus,
    RoomAvailabilityStatus,
    InMemoryRoomRepository,
)

from agent.staff import StaffRecord, StaffRole  # Adjust to your actual module
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService
from agent.actor_context import ActorContext

from agent.locations import InMemoryLocationRepository, LocationService
from agent.location_authorization_policy import LocationAuthorizationPolicy
from agent.room_authorization_policy import RoomAuthorizationPolicy

from agent.authorization_service import AuthorizationService
from agent.staff_service import StaffService
from agent.tenant_membership_service import TenantMembershipService


@pytest.fixture
def actor_context():
    return ActorContext(
        actor_type=ActivityActorType.STAFF,
        actor_id="staff_001",
        user_id="user_001",
        staff_id="staff_001",
        business_id="hotel",
        client_id="gardenia",
        staff_role=StaffRole.FRONT_OFFICE_MANAGER,
    )


@pytest.fixture
def staff_record():
    return StaffRecord(
        staff_id="staff_001",
        user_id="user_001",
        business_id="hotel",
        client_id="gardenia",
        full_name="Test Manager",
        department_id=uuid4(),
        role=StaffRole.FRONT_OFFICE_MANAGER,
        is_active=True,
    )



@pytest.fixture
def authorization_service():
    return Mock(spec=AuthorizationService)


@pytest.fixture
def staff_service(staff_record):
    service = Mock(spec=StaffService)

    service.get_staff.return_value = staff_record

    return service


@pytest.fixture
def tenant_membership_service():
    return Mock(spec=TenantMembershipService)


@pytest.fixture
def location_repository():
    return InMemoryLocationRepository()


@pytest.fixture
def room_repository():
    return InMemoryRoomRepository([])



@pytest.fixture
def location_authorization_policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    location_repository,
):
    return LocationAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        location_repository=location_repository,
    )


@pytest.fixture
def authorization_policy(
    authorization_service,
    staff_service,
    tenant_membership_service,
    room_repository,
):
    return RoomAuthorizationPolicy(
        authorization_service=authorization_service,
        staff_service=staff_service,
        tenant_membership_service=tenant_membership_service,
        room_repository=room_repository,
    )




@pytest.fixture
def create_service(
    room_repository,
    location_repository,
    location_authorization_policy,
    authorization_policy,
):
    def _create_service():

        activity_log_repository = InMemoryActivityLogRepository()

        activity_log_service = ActivityLogService(
            activity_log_repository
        )

        location_service = LocationService(
            location_repository,
            activity_log_service,
            location_authorization_policy,
        )

        service = RoomService(
            room_repository,
            location_service,
            activity_log_service,
            authorization_policy=authorization_policy,
        )

        return (
            service,
            room_repository,
            activity_log_repository,
            location_service,
        )

    return _create_service


def create_room_input(room_number="305"):
    return RoomCreate(
        room_number=room_number,
        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.DIRTY,
        availability_status=RoomAvailabilityStatus.AVAILABLE,
    )



def test_create_room(create_service, actor_context):

    (
        service,
        repository,
        activity_log_repository,
        location_service,
    ) = create_service()

    room = service.create_room(
        create_room_input(),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert isinstance(room, RoomRecord)
    assert room.room_number == "305"

    assert len(activity_log_repository._records) == 1

    activity = activity_log_repository._records[0]

    assert activity.action == "room_created"
    assert activity.category == ActivityCategory.ROOM
    assert activity.entity_type == "room"
    assert activity.entity_id == str(room.room_id)

    assert activity.actor_type == actor_context.actor_type
    assert activity.actor_id == actor_context.actor_id
    assert activity.staff_id == actor_context.staff_id


def test_room_id_generated(create_service, actor_context):

    service, _, _, _ = create_service()

    room = service.create_room(
        create_room_input(),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert room.room_id is not None


def test_tenant_context(create_service, actor_context):

    service, _, _, _ = create_service()

    room = service.create_room(
        create_room_input(),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert room.business_id == "hotel"
    assert room.client_id == "gardenia"


def test_duplicate_room_rejected(create_service, actor_context):

    service, _, _, _ = create_service()

    service.create_room(
        create_room_input(),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    with pytest.raises(ValueError):
        service.create_room(
            create_room_input(),
            "hotel",
            "gardenia",
            actor_context=actor_context,
        )


def test_get_room_by_number(create_service, actor_context):

    service, _, _, _ = create_service()

    service.create_room(
        create_room_input(),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    room = service.get_room_by_number(
        "305",
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert room is not None
    assert room.room_number == "305"


def test_list_rooms(create_service, actor_context):

    service, _, _, _ = create_service()

    service.create_room(
        create_room_input("305"),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    service.create_room(
        create_room_input("306"),
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    rooms = service.list_rooms(
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert len(rooms) == 2


def test_out_of_order_room(create_service, actor_context):

    service, _, _, _ = create_service()

    data = RoomCreate(
        room_number="401",
        occupancy_status=OccupancyStatus.VACANT,
        housekeeping_status=HousekeepingStatus.DIRTY,
        availability_status=RoomAvailabilityStatus.OUT_OF_ORDER,
        out_of_order_reason="AC maintenance",
    )

    room = service.create_room(
        data,
        "hotel",
        "gardenia",
        actor_context=actor_context,
    )

    assert room.out_of_order_since is not None
    assert room.out_of_order_reason == "AC maintenance"
    assert room.availability_status == RoomAvailabilityStatus.OUT_OF_ORDER