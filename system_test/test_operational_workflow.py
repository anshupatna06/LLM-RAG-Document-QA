# import pytest

# from uuid import uuid4
# from datetime import datetime, timezone

# from pydantic import ValidationError

# from agent.operational_tasks import (
#     OperationalTaskService,
#     InMemoryOperationalTaskRepository,
#     TaskSourceType,
#     OperationalTaskStatus,
# )
# from agent.service_requests import InMemoryServiceRequestRecordRepository, ServiceRequestService
# from agent.task_schedule_occurrence_service import TaskScheduleOccurrenceService
# from agent.task_schedule_occurrence_repository import InMemoryTaskScheduleOccurrenceRepository



# from agent.rooms import (
#     RoomService,
#     InMemoryRoomRepository,
#     RoomCreate,
#     OccupancyStatus,
#     HousekeepingStatus,
#     RoomAvailabilityStatus,
# )

# from agent.task_schedule_service import TaskScheduleService
# from agent.task_schedules import ScheduleFrequency
# from agent.task_schedule_repository import InMemoryTaskScheduleRepository

# from agent.departments import DepartmentService
# from agent.departments import InMemoryDepartmentRepository

# from agent.staff_service import StaffService
# from agent.staff_repository import InMemoryStaffRepository
# from agent.staff import StaffRole

# from agent.locations import LocationService, LocationType
# from agent.locations import InMemoryLocationRepository
# from agent.actor_context import ActorContext

# from agent.operational_tasks import (
#     OperationalTaskService,
#     TaskPriority,
#     TaskPrioritySource,
#     OperationalTaskStatus,
#     OperationalTaskRecord,
#     TaskSourceType,
#     ActivityActorType,
# )

# from agent.operational_tasks import (
#     InMemoryOperationalTaskRepository,
# )

# from agent.work_assignment_service import WorkAssignmentService
# from agent.work_assignment_repository import (
#     InMemoryWorkAssignmentRepository,
# )

# from agent.activity_logs import ActivityActorType
# from agent.activity_log_repository import InMemoryActivityLogRepository
# from agent.activity_log_service import ActivityLogService



# BUSINESS_ID = "hotel"
# CLIENT_ID = "gardenia"


# @pytest.fixture
# def department_service():
#     repository = InMemoryDepartmentRepository()
#     return DepartmentService(repository)


# @pytest.fixture
# def staff_service(department_service):
#     repository = InMemoryStaffRepository()
#     return StaffService(repository, department_service)


# @pytest.fixture
# def activity_log_service():
#     repository = InMemoryActivityLogRepository()
#     return ActivityLogService(repository)


# @pytest.fixture
# def repositories():

#     return {
#         "departments": InMemoryDepartmentRepository(),
#         "locations": InMemoryLocationRepository(),
#         "rooms": InMemoryRoomRepository(),
#         "tasks": InMemoryOperationalTaskRepository(),
#         "activity": InMemoryActivityLogRepository(),
#         "occurrences": InMemoryTaskScheduleOccurrenceRepository(),
#         "schedules": InMemoryTaskScheduleRepository(),
#     }


# @pytest.fixture
# def operational_task_service(
#     repositories,
#     department_service,
#     location_service,
#     activity_log_service,
# ):
#     repository = InMemoryOperationalTaskRepository()

#     room_service = RoomService(
#         repositories["rooms"]
#     )

#     # ServiceRequest dependencies
#     request_repository = InMemoryServiceRequestRecordRepository()

#     request_service = ServiceRequestService(
#         room_service,
#         location_service,
#         request_repository,
#         activity_log_service
#     )

#     occurrence_service = TaskScheduleOccurrenceService(
#         repositories["occurrences"]
#     )

#     return OperationalTaskService(
#         repository=repository,
#         department_service=department_service,
#         location_service=location_service,
#         room_service=None,
#         request_service=request_service,
#         occurrence_service=occurrence_service,
#         activity_log_service=activity_log_service,
#     )


# @pytest.fixture
# def operational_task_data():
#     return {
#         "task_id": uuid4(),
#         "business_id": "hotel",
#         "client_id": "gardenia",
#         "department_id": uuid4(),
#         "title": "Clean room 305",
#         "description": "Prepare room for the next guest",
#         "priority": TaskPriority.NORMAL,
#         "priority_source": TaskPrioritySource.SYSTEM,
#         "requires_verification": True,
#         "status": OperationalTaskStatus.OPEN,
#         "source_type": TaskSourceType.MANUAL,
#         "created_by_type": ActivityActorType.SYSTEM,
#         "created_by_id": "system",
#         "created_at": datetime.now(timezone.utc),
#         "updated_at": datetime.now(timezone.utc),
#     }


# @pytest.fixture
# def work_assignment_service(
#     operational_task_service,
#     staff_service,
#     activity_log_service,
# ):
#     repository = InMemoryWorkAssignmentRepository()

#     return WorkAssignmentService(
#         repository=repository,
#         operational_task_service=operational_task_service,
#         activity_log_service=activity_log_service,
#         staff_service=staff_service,
#     )

# @pytest.fixture
# def location_service():
#     repository = InMemoryLocationRepository()
#     return LocationService(repository)



# def test_operational_workflow_integrates_all_entities(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     # 1. Create department.
#     department = department_service.create_department(
#         name="Reception",
#         code="REC",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     # 2. Create staff members.
#     staff_101 = staff_service.create_staff(
#         staff_id="staff_101",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         full_name="Rahul Sharma",
#         department_id=department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     staff_102 = staff_service.create_staff(
#         staff_id="staff_102",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         full_name="Amit Kumar",
#         department_id=department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     # 3. Create operational task.
#     task = operational_task_service.create_task(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         department_id=department.department_id,
#         title="Prepare guest room",
#         description="Check room readiness",
#         actor_context=system_actor,
#         requires_verification=True,
#         priority=TaskPriority.NORMAL,
#         priority_source=TaskPrioritySource.SYSTEM,
#         source_type=TaskSourceType.MANUAL,
#     )

#     # 4. Assign first staff member.
#     first_assignment = work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         staff_id=staff_101.staff_id,
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test",
#     )

#     # 5. Assign second staff member.
#     second_assignment = work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         staff_id=staff_102.staff_id,
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test",
#     )

#     # 6. Verify relationships.
#     assert task.department_id == department.department_id

#     assert staff_101.department_id == department.department_id
#     assert staff_102.department_id == department.department_id

#     assert first_assignment.task_id == task.task_id
#     assert second_assignment.task_id == task.task_id

#     assert first_assignment.staff_id == staff_101.staff_id
#     assert second_assignment.staff_id == staff_102.staff_id

#     assert first_assignment.is_lead is True
#     assert second_assignment.is_lead is False



# def test_location_integrates_with_operational_task(
#     department_service,
#     location_service,
#     operational_task_service,
# ):
#     # 1. Create department.
#     department = department_service.create_department(
#         name="Reception",
#         code="REC",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     # 2. Create location.
#     location = location_service.create_location(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         name="Reception Desk",
#         location_type=LocationType.PUBLIC_AREA,
#         description="Main hotel reception",
#     )

#     # 3. Create task targeting this location.
#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     task = operational_task_service.create_task(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         department_id=department.department_id,
#         title="Handle guest enquiry",
#         description="Assist the guest at reception",
#         actor_context=system_actor,
#         requires_verification=False,
#         location_id=location.location_id,
#         source_type=TaskSourceType.MANUAL,
#     )

#     # 4. Verify relationship.
#     assert task.location_id == location.location_id

#     # 5. Verify the actual location can be retrieved.
#     retrieved_location = location_service.get_location(
#         location_id=task.location_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     assert retrieved_location.location_id == location.location_id
#     assert retrieved_location.name == "Reception Desk"



# def test_operational_task_rejects_inactive_location(
#     department_service,
#     location_service,
#     operational_task_service,
# ):
#     department = department_service.create_department(
#         name="Reception",
#         code="REC",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     location = location_service.create_location(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         name="Reception Desk",
#         location_type=LocationType.PUBLIC_AREA,
#     )

#     location_service.deactivate_location(
#         location_id=location.location_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     with pytest.raises(
#         ValueError,
#         match="Inactive locations cannot receive new tasks",
#     ):
#         operational_task_service.create_task(
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             department_id=department.department_id,
#             title="Handle guest enquiry",
#             actor_context=system_actor,
#             requires_verification=False,
#             location_id=location.location_id,
#             source_type=TaskSourceType.MANUAL,
#         )




# def test_work_assignment_rejects_cross_tenant_staff(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     # 1. Create departments for two tenants.
#     gardenia_department = department_service.create_department(
#         name="Reception",
#         code="REC",
#         business_id=BUSINESS_ID,
#         client_id="gardenia",
#     )

#     taj_department = department_service.create_department(
#         name="Reception",
#         code="REC",
#         business_id=BUSINESS_ID,
#         client_id="taj",
#     )

#     # 2. Create staff in each tenant.
#     gardenia_staff = staff_service.create_staff(
#         staff_id="gardenia_staff_101",
#         business_id=BUSINESS_ID,
#         client_id="gardenia",
#         full_name="Rahul Sharma",
#         department_id=gardenia_department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     taj_staff = staff_service.create_staff(
#         staff_id="taj_staff_101",
#         business_id=BUSINESS_ID,
#         client_id="taj",
#         full_name="Amit Kumar",
#         department_id=taj_department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     # 3. Create a task for Gardenia.
#     task = operational_task_service.create_task(
#         business_id=BUSINESS_ID,
#         client_id="gardenia",
#         department_id=gardenia_department.department_id,
#         title="Handle guest enquiry",
#         actor_context=system_actor,
#         requires_verification=False,
#         source_type=TaskSourceType.MANUAL,
#     )

#     # 4. Gardenia staff should be assignable.
#     assignment = work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id="gardenia",
#         staff_id=gardenia_staff.staff_id,
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test",
#     )

#     assert assignment.staff_id == gardenia_staff.staff_id

#     # 5. Taj staff must not be assignable to Gardenia's task.
#     with pytest.raises(ValueError, match="Staff member not found"):
#         work_assignment_service.assign_staff(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id="gardenia",
#             staff_id=taj_staff.staff_id,
#             actor_type=ActivityActorType.SYSTEM,
#             actor_id="system:test",
#         )







# def test_complete_task_lifecycle_preserves_work_assignments(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     # --------------------------------------------------
#     # 1. Create a department
#     # --------------------------------------------------

#     department = department_service.create_department(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         name="Reception",
#         code="REC",
#     )

#     # --------------------------------------------------
#     # 2. Create two staff members
#     # --------------------------------------------------

#     first_staff = staff_service.create_staff(
#         staff_id="lifecycle_staff_101",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         full_name="Reception Staff 101",
#         department_id=department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     second_staff = staff_service.create_staff(
#         staff_id="lifecycle_staff_102",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         full_name="Reception Staff 102",
#         department_id=department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )

#     # --------------------------------------------------
#     # 3. Create a task requiring verification
#     # --------------------------------------------------

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system"
#     )

#     task = operational_task_service.create_task(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         department_id=department.department_id,
#         title="Prepare guest arrival arrangements",
#         description="Prepare the reception area for an incoming guest.",
#         actor_context=system_actor,
#         requires_verification=True,
#     )

#     assert task.status == OperationalTaskStatus.OPEN

#     # --------------------------------------------------
#     # 4. Assign both staff members
#     # --------------------------------------------------

#     first_assignment = work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         staff_id=first_staff.staff_id,
#          actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test",
#     )

#     second_assignment = work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         staff_id=second_staff.staff_id,
#          actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test",
#     )

#     assert first_assignment.is_lead is True
#     assert second_assignment.is_lead is False

#     # --------------------------------------------------
#     # 5. OPEN -> IN_PROGRESS
#     # --------------------------------------------------
    

#     started_task = operational_task_service.start_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor
#     )

#     assert started_task.status == OperationalTaskStatus.IN_PROGRESS

#     # --------------------------------------------------
#     # 6. IN_PROGRESS -> AWAITING_VERIFICATION
#     # --------------------------------------------------

#     submitted_task = operational_task_service.submit_for_verification(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#         completion_note="Preparation completed.",
#     )

#     assert submitted_task.status == OperationalTaskStatus.AWAITING_VERIFICATION
#     assert submitted_task.completed_by_id == "system"
#     assert submitted_task.completed_at is not None

#     # --------------------------------------------------
#     # 7. AWAITING_VERIFICATION -> COMPLETED
#     # --------------------------------------------------

#     verified_task = operational_task_service.verify_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#         verification_note="Preparation verified.",
#     )

#     assert verified_task.status == OperationalTaskStatus.COMPLETED
#     assert verified_task.verified_by_id == "system"
#     assert verified_task.verified_at is not None

#     # --------------------------------------------------
#     # 8. Verify assignments remain intact
#     # --------------------------------------------------

#     assignments = work_assignment_service.get_task_assignments(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     active_assignments = [
#         assignment
#         for assignment in assignments
#         if assignment.removed_at is None
#     ]

#     assert len(active_assignments) == 2

#     assert sum(
#         assignment.is_lead
#         for assignment in active_assignments
#     ) == 1

#     assert any(
#         assignment.staff_id == first_staff.staff_id
#         and assignment.is_lead
#         for assignment in active_assignments
#     )

#     assert any(
#         assignment.staff_id == second_staff.staff_id
#         and not assignment.is_lead
#         for assignment in active_assignments
#     )




# def _create_workflow_department(department_service):
#     return department_service.create_department(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         name="Reception",
#         code="REC",
#     )


# def _create_workflow_task(
#     operational_task_service,
#     department,
#     *,
#     actor_context: ActorContext,
#     requires_verification=True,
# ):
#     return operational_task_service.create_task(
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         department_id=department.department_id,
#         title="Test operational task",
#         actor_context=actor_context,
#         requires_verification=requires_verification,
#     )



# def _create_workflow_staff(staff_service, department):
#     return staff_service.create_staff(
#         staff_id="edge_case_staff_101",
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         full_name="Edge Case Staff",
#         department_id=department.department_id,
#         role=StaffRole.RECEPTIONIST,
#     )




# def test_cannot_start_task_twice(
#     department_service,
#     operational_task_service,
# ):
#     department = _create_workflow_department(department_service)
#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#     )

    

#     operational_task_service.start_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#     )

#     with pytest.raises(ValueError, match="Only open tasks can be started"):
#         operational_task_service.start_task(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             actor_context=system_actor,
#         )




# def test_cannot_submit_non_verification_task(
#     department_service,
#     operational_task_service,
# ):
#     department = _create_workflow_department(department_service)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#         requires_verification=False,
#     )

    

#     operational_task_service.start_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#     )

#     with pytest.raises(
#         ValueError,
#         match="This task does not require verification",
#     ):
#         operational_task_service.submit_for_verification(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             actor_context=system_actor,
#         )





# def test_cannot_directly_complete_verification_required_task(
#     department_service,
#     operational_task_service,
# ):
#     department = _create_workflow_department(department_service)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#         requires_verification=True,
#     )

#     operational_task_service.start_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#     )

#     with pytest.raises(
#         ValueError,
#         match="This task requires verification",
#     ):
#         operational_task_service.complete_task(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             actor_context=system_actor,
#         )





# def test_cannot_verify_task_before_submission(
#     department_service,
#     operational_task_service,
# ):
#     department = _create_workflow_department(department_service)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#     )

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:task_scheduler"
#     )

#     with pytest.raises(
#         ValueError,
#         match="Only tasks awaiting verification can be verified",
#     ):
#         operational_task_service.verify_task(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             actor_context=system_actor,
#         )




# def test_cannot_assign_staff_to_completed_task(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     department = _create_workflow_department(department_service)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     staff = _create_workflow_staff(
#         staff_service,
#         department,
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#         requires_verification=False,
#     )
#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:task_scheduler"
#     )

#     operational_task_service.start_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#     )

#     operational_task_service.complete_task(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         actor_context=system_actor,
#         completion_note="Task completed.",
#     )

#     with pytest.raises(ValueError):
#         work_assignment_service.assign_staff(
#             task_id=task.task_id,
#             business_id=BUSINESS_ID,
#             client_id=CLIENT_ID,
#             staff_id=staff.staff_id,
#             actor_type=ActivityActorType.SYSTEM,
#             actor_id="system",
#         )




# def _assign_workflow_staff(
#     work_assignment_service,
#     task,
#     staff,
# ):
#     return work_assignment_service.assign_staff(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#         staff_id=staff.staff_id,
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system",
#     )




# def test_reject_duplicate_active_assignment(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     department = _create_workflow_department(department_service)
#     staff = _create_workflow_staff(staff_service, department)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )
#     task = _create_workflow_task(operational_task_service, department,actor_context=system_actor)

#     first_assignment = _assign_workflow_staff(
#         work_assignment_service, task, staff
#     )

#     with pytest.raises(ValueError):
#         _assign_workflow_staff(
#             work_assignment_service, task, staff
#         )

#     assignments = work_assignment_service.get_task_assignments(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     active_assignments = [
#         item for item in assignments
#         if item.removed_at is None
#     ]

#     assert len(active_assignments) == 1
#     assert active_assignments[0].assignment_id == first_assignment.assignment_id





# def test_reject_assignment_of_inactive_staff(
#     department_service,
#     staff_service,
#     operational_task_service,
#     work_assignment_service,
# ):
#     department = _create_workflow_department(department_service)

#     system_actor = ActorContext(
#         actor_type=ActivityActorType.SYSTEM,
#         actor_id="system:test"
#     )

#     staff = _create_workflow_staff(
#         staff_service,
#         department,
#     )

#     task = _create_workflow_task(
#         operational_task_service,
#         department,
#         actor_context=system_actor,
#     )

#     # Deactivate the staff member.
#     staff_service.deactivate_staff(
#         staff_id=staff.staff_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     # Assignment must be rejected.
#     with pytest.raises(
#         ValueError,
#         match="Cannot assign inactive staff",
#     ):
#         _assign_workflow_staff(
#             work_assignment_service,
#             task,
#             staff,
#         )

#     # Confirm the staff record still exists.
#     inactive_staff = staff_service.get_staff(
#         staff_id=staff.staff_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     assert inactive_staff is not None
#     assert inactive_staff.is_active is False

#     # Confirm no assignment was created.
#     assignments = work_assignment_service.get_task_assignments(
#         task_id=task.task_id,
#         business_id=BUSINESS_ID,
#         client_id=CLIENT_ID,
#     )

#     assert len(assignments) == 0




# def test_scheduled_task_requires_occurrence_reference(
#     operational_task_data,
# ):
#     data = {
#         **operational_task_data,
#         "source_type": TaskSourceType.TASK_SCHEDULE,
#         "source_task_schedule_id": uuid4(),
#         "source_schedule_occurrence_id": None,
#     }

#     with pytest.raises(ValidationError):
#         OperationalTaskRecord(**data)


# def test_scheduled_task_accepts_both_schedule_references(
#     operational_task_data,
# ):
#     data = {
#         **operational_task_data,
#         "source_type": TaskSourceType.TASK_SCHEDULE,
#         "source_task_schedule_id": uuid4(),
#         "source_schedule_occurrence_id": uuid4(),
#     }

#     task = OperationalTaskRecord(**data)

#     assert task.source_task_schedule_id is not None
#     assert task.source_schedule_occurrence_id is not None

# def test_manual_task_rejects_occurrence_reference(
#     operational_task_data,
# ):
#     data = {
#         **operational_task_data,
#         "source_type": TaskSourceType.MANUAL,
#         "source_schedule_occurrence_id": uuid4(),
#     }

#     with pytest.raises(ValidationError):
#         OperationalTaskRecord(**data)


# def test_service_request_task_rejects_occurrence_reference(
#     operational_task_data,
# ):
#     data = {
#         **operational_task_data,
#         "source_type": TaskSourceType.SERVICE_REQUEST,
#         "source_service_request_id": uuid4(),
#         "source_schedule_occurrence_id": uuid4(),
#         }
    

#     with pytest.raises(ValidationError):
#         OperationalTaskRecord(**data)


# def test_system_event_task_rejects_occurrence_reference(
#     operational_task_data,
# ):
#     data = {
#         **operational_task_data,
#         "source_type": TaskSourceType.SYSTEM_EVENT,
#         "source_event_id": uuid4(),
#         "source_schedule_occurrence_id": uuid4(),
#     }

#     with pytest.raises(ValidationError):
#         OperationalTaskRecord(**data)



# @pytest.fixture
# def operational_task_repository():
#     return InMemoryOperationalTaskRepository()



# @pytest.fixture
# def scheduled_task():
#     now = datetime.now(timezone.utc)

#     return OperationalTaskRecord(
#         task_id=uuid4(),
#         business_id="hotel",
#         client_id="gardenia",
#         department_id=uuid4(),
#         title="Clean room 305",
#         description="Prepare room for the next guest",
#         priority=TaskPriority.NORMAL,
#         priority_source=TaskPrioritySource.SYSTEM,
#         requires_verification=True,
#         status=OperationalTaskStatus.OPEN,
#         source_type=TaskSourceType.TASK_SCHEDULE,
#         source_task_schedule_id=uuid4(),
#         source_schedule_occurrence_id=uuid4(),
#         created_by_type=ActivityActorType.SYSTEM,
#         created_by_id="system",
#         created_at=now,
#         updated_at=now,
#     )


# @pytest.fixture
# def operational_task():
#     now = datetime.now(timezone.utc)

#     return OperationalTaskRecord(
#         task_id=uuid4(),
#         business_id="hotel",
#         client_id="gardenia",
#         department_id=uuid4(),
#         title="Inspect room 305",
#         description="Inspect room condition",
#         priority=TaskPriority.NORMAL,
#         priority_source=TaskPrioritySource.SYSTEM,
#         requires_verification=True,
#         status=OperationalTaskStatus.OPEN,
#         source_type=TaskSourceType.MANUAL,
#         created_by_type=ActivityActorType.SYSTEM,
#         created_by_id="system",
#         created_at=now,
#         updated_at=now,
#     )


# def test_get_by_schedule_occurrence(
#     operational_task_repository,
#     scheduled_task,
# ):
#     operational_task_repository.add(scheduled_task)

#     result = operational_task_repository.get_by_schedule_occurrence(
#         scheduled_task.source_schedule_occurrence_id,
#         scheduled_task.business_id,
#         scheduled_task.client_id,
#     )

#     assert result == scheduled_task



# def test_add_rejects_duplicate_schedule_occurrence(
#     operational_task_repository,
#     scheduled_task,
# ):
#     operational_task_repository.add(scheduled_task)

#     duplicate_task = scheduled_task.model_copy(
#         update={"task_id": uuid4()}
#     )

#     with pytest.raises(ValueError, match="schedule occurrence"):
#         operational_task_repository.add(duplicate_task)



# def test_same_occurrence_allowed_for_different_tenant(
#     operational_task_repository,
#     scheduled_task,
# ):
#     operational_task_repository.add(scheduled_task)

#     other_tenant_task = scheduled_task.model_copy(
#         update={
#             "task_id": uuid4(),
#             "business_id": "clinic",
#             "client_id": "client_002",
#         }
#     )

#     result = operational_task_repository.add(other_tenant_task)

#     assert result == other_tenant_task



# def test_get_by_schedule_occurrence_is_tenant_scoped(
#     operational_task_repository,
#     scheduled_task,
# ):
#     operational_task_repository.add(scheduled_task)

#     result = operational_task_repository.get_by_schedule_occurrence(
#         scheduled_task.source_schedule_occurrence_id,
#         "clinic",
#         "client_002",
#     )

#     assert result is None


# def test_add_allows_multiple_tasks_without_occurrence_reference(
#     operational_task_repository,
#     operational_task,
# ):
#     first_task = operational_task

#     second_task = operational_task.model_copy(
#         update={"task_id": uuid4()}
#     )

#     operational_task_repository.add(first_task)
#     operational_task_repository.add(second_task)

#     assert len(operational_task_repository.storage) == 2



# def test_get_existing_occurrence_task(
#     operational_task_service,
#     scheduled_task,
# ):
#     operational_task_service.repository.add(scheduled_task)

#     result = operational_task_service.get_task_by_schedule_occurrence(
#         scheduled_task.source_schedule_occurrence_id,
#         scheduled_task.business_id,
#         scheduled_task.client_id,
#     )

#     assert result == scheduled_task



# def test_get_nonexistent_occurrence_task(
#     operational_task_service,
#     scheduled_task,
# ):
#     operational_task_service.repository.add(scheduled_task)

#     result = operational_task_service.get_task_by_schedule_occurrence(
#         uuid4(),
#         scheduled_task.business_id,
#         scheduled_task.client_id,
#     )

#     assert result is None



# def test_get_occurrence_task_for_unknown_tenant(
#     operational_task_service,
#     scheduled_task,
# ):
#     operational_task_service.repository.add(scheduled_task)

#     result = operational_task_service.get_task_by_schedule_occurrence(
#         scheduled_task.source_schedule_occurrence_id,
#         "unknown_hotel",
#         scheduled_task.client_id,
#     )

#     assert result is None