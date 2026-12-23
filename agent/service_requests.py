from datetime import datetime
# from agent.rooms import room_service
from uuid import uuid4, UUID
from agent.activity_logs import ActivityActorType, ActivityCategory
from agent.activity_log_repository import InMemoryActivityLogRepository
from agent.activity_log_service import ActivityLogService
from agent.locations import InMemoryLocationRepository, LocationService
from agent.actor_context import ActorContext
from agent.authorization_service import AuthorizationError
from agent.permissions import Permission
from agent.service_request_authorization_policy import ServiceRequestAuthorizationPolicy

SERVICE_REQUESTS = []
REQUEST_COUNTER = 1000

from agent.departments import InMemoryDepartmentRepository, DepartmentService
from agent.tenant_membership_repository import InMemoryTenantMembershipRepository
from agent.authorization_service import AuthorizationService
from agent.user_repository import InMemoryUserRepository
from agent.user_service import UserService
from agent.staff_service import StaffService

from agent.staff_repository import InMemoryStaffRepository
from agent.departments import InMemoryDepartmentRepository, DepartmentService
from agent.tenant_membership_repository import InMemoryTenantMembershipRepository
from agent.staff_authorization_policy import StaffAuthorizationPolicy
from agent.department_authorization_policy import DepartmentAuthorizationPolicy
from agent.work_assignment_repository import InMemoryWorkAssignmentRepository
from agent.work_assignment_service import WorkAssignmentService
from agent.work_assignment_authorization import WorkAssignmentAuthorizationPolicy
from agent.task_schedule_occurrence_authorization_policy import TaskScheduleOccurrenceAuthorizationPolicy
from agent.scheduler_capability import SchedulerCapability
from agent.task_schedule_occurrence_service import TaskScheduleOccurrenceService
from agent.task_schedule_occurrence_repository import InMemoryTaskScheduleOccurrenceRepository
from agent.task_schedule_repository import InMemoryTaskScheduleRepository
from agent.task_schedule_service import TaskScheduleService
from agent.guest_session_repository import InMemoryGuestSessionRepository
from agent.guest_session_service import GuestSessionService
from agent.service_request_authorization_policy import ServiceRequestAuthorizationPolicy

from agent.operational_task_authorization import OperationalTaskAuthorizationPolicy
from agent.operational_tasks import InMemoryOperationalTaskRepository, OperationalTaskService
from agent.tenant_membership_service import TenantMembershipService




ALLOWED_STATUS = {
    "pending",
    "in_progress",
    "completed"
}




VALID_TRANSITIONS = {
    "pending": ["in_progress"],
    "in_progress": ["completed"],
    "completed": []
}




class ServiceRequestService:
    """
    Coordinates ServiceRequest business operations.

    Storage operations are delegated to the repository.
    """

    def __init__(self, room_service, location_service, record_repository, activity_log_service, authorization_policy):
        #self.repository = repository
        self.room_service = room_service
        self.location_service = location_service
        self.record_repository = record_repository
        self.activity_log_service = activity_log_service
        self.authorization_policy = authorization_policy


    # def _get_request_actor_type(
    #     self,
    #     actor_context: ActorContext,
    # ) -> RequestActorType:
    #     try:
    #         return RequestActorType(actor_context.actor_type.value)
    #     except ValueError:
    #         raise ValueError(
    #             f"Actor type {actor_context.actor_type.value} "
    #             "is not supported by ServiceRequest"
    #         )


    def create_domain_request(
        self,
        room_number,
        request_type,
        business_id,
        client_id,
        quantity=None,
        unit=None,
        display_text=None,
        category=None,
        description=None,
        parent_request_id=None,
        location_id=None,
        location_details=None,
        *,
        actor_context:ActorContext,
    ):
        """
        Create a ServiceRequestRecord using the resolved Room identity.

        This is the new domain creation path.
        The legacy create_request method remains unchanged for now.
        """


        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()
        print("GUEST REQUEST: actor resolved")
        # 1. Resolve the room within the requesting tenant.


        # Exactly one target must be provided.
        print("GUEST REQUEST: validating target")
        if (room_number is None) == (location_id is None):
            raise ValueError(
                "Provide exactly one of room_number or location_id"
            )

        room = None
        location = None

        if room_number is not None:
            room = self.room_service.get_room_for_guest_service_request(
                room_number,
                business_id,
                client_id,
                actor_context=actor_context
            )

            if room is None:
                raise ValueError(
                    f"Room {room_number} does not exist for this client"
                )

        else:

            if not isinstance(location_id, UUID):
                raise ValueError("A valid location_id is required.")

            location = self.location_service.get_location_for_service_request(
                location_id,
                business_id,
                client_id
            )

            if location is None:
                raise ValueError(
                    f"Location {location_id} does not exist for this client"
                )

            if not location.is_active:
                raise ValueError(
                    f"Location {location_id} is inactive"
                )


        print("GUEST REQUEST: checking creation authorization")
        self.authorization_policy.authorize_request_creation(
            actor=actor_context,
            room_id=room.room_id if room else None,
            location_id=location.location_id if location else None,
        )

        print("GUEST REQUEST: creation authorization passed")
        now = datetime.now(timezone.utc)

        # Validate parent request, if provided.
        self._validate_parent_request(
            parent_request_id,
            business_id,
            client_id
        )

        # 3. Construct the domain record.
        record = ServiceRequestRecord(
            request_id=uuid4(),

            business_id=business_id,
            client_id=client_id,

            room_id=room.room_id if room else None,
            location_id=location.location_id if location else None,
            location_details=location_details,

            category=category or request_type,
            request_type=request_type,
            description=description or display_text or request_type,

            quantity=quantity,
            unit=unit,
            display_text=display_text,

            priority=RequestPriority.NORMAL,
            priority_source=PrioritySource.SYSTEM,

            status=ServiceRequestStatus.PENDING,

            created_by_type=actor_context.actor_type,
            created_by_id=actor_context.actor_id,

            created_at=now,
            updated_at=now,

            parent_request_id=parent_request_id
        )

        # 4. Persist the domain record.
        self.record_repository.add(record)

        self.activity_log_service.log_activity(
        business_id=record.business_id,
        client_id=record.client_id,

        actor_type=actor_context.actor_type,
        actor_id=actor_context.actor_id,
        user_id=actor_context.user_id,
        staff_id=actor_context.staff_id,
        platform_admin_id=actor_context.platform_admin_id,
        guest_session_id=actor_context.guest_session_id,
        tenant_membership_id=actor_context.tenant_membership_id,
        tenant_membership_role=actor_context.tenant_membership_role,
        action="created",
        category=ActivityCategory.SERVICE_REQUEST,

        entity_type="service_request",
        entity_id=str(record.request_id),

        description="Service request created",

        changes={
            "status": {
                "old": None,
                "new": ServiceRequestStatus.PENDING.value,
            }
        },

        metadata={
            "room_id": str(record.room_id) if record.room_id else None,
            "location_id": str(record.location_id) if record.location_id else None,
            "request_type": record.request_type,
            "priority": record.priority.value,
        },
    )

        return record



  

    def list_domain_requests(
        self,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
    ):

        self.authorization_policy.authorize_service_request_listing(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )

        if actor_context.actor_type == ActivityActorType.GUEST:

            records = self.record_repository.list_by_creator(
                business_id,
                client_id,
                ActivityActorType.GUEST,
                actor_context.guest_session_id,
            )

        else:

            records = self.record_repository.list_by_tenant(
                business_id,
                client_id
            )

        return [
            serialize_service_request(record, self.room_service, self.location_service, actor_context=actor_context)
            for record in records
        ]



    def submit_for_verification(
        self,
        request_id,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
    ):
        # 1. Validate actor context and tenant scope.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if actor_context.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER
        }:
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 2. Retrieve request within tenant.
        request = self.record_repository.get_by_id(
            request_id,
            business_id,
            client_id
        )

        if request is None:
            return {
                "success": False,
                "reason": "request_not_found"
            }

        # 3. Authorize the submission.
        self.authorization_policy.authorize_service_request_action(
            actor=actor_context,
            permission=Permission.SERVICE_REQUEST_SUBMIT_FOR_VERIFICATION,
            request=request
        )

        # 4. Verify current lifecycle state.
        if request.status != ServiceRequestStatus.IN_PROGRESS:
            return {
                "success": False,
                "reason": "invalid_transition",
                "current_status": request.status.value
            }

        # 5. Prepare submission metadata.
        now = datetime.now(timezone.utc)

        changes = {
            "status": ServiceRequestStatus.AWAITING_VERIFICATION,
            "updated_at": now,
            "verification_requested_at": now,
            "verification_requested_by_id": actor_context.actor_id
        }

        # 6. Construct updated immutable record.
        updated_request = request.model_copy(
            update=changes
        )

        updated_request = ServiceRequestRecord.model_validate(
            updated_request.model_dump()
        )

        # 7. Persist.
        self.record_repository.update(
            request,
            updated_request
        )

        # 8. Record the verification submission event.
        self.activity_log_service.log_activity(
            business_id=updated_request.business_id,
            client_id=updated_request.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="submitted_for_verification",
            category=ActivityCategory.SERVICE_REQUEST,

            entity_type="service_request",
            entity_id=str(updated_request.request_id),

            description="Service request submitted for verification",

            changes={
                "status": {
                    "old": request.status.value,
                    "new": updated_request.status.value,
                }
            },

            metadata={
                "submitted_by_id": (
                    updated_request.verification_requested_by_id
                ),
                "verification_requested_at": (
                    updated_request.verification_requested_at.isoformat()
                ),
                "room_id": (
                    str(updated_request.room_id)
                    if updated_request.room_id else None
                ),
                "location_id": (
                    str(updated_request.location_id)
                    if updated_request.location_id else None
                ),
            },
        )

        return {
            "success": True,
            "request": serialize_service_request(
                updated_request,
                self.room_service,
                self.location_service,
                actor_context=actor_context
            )
        }




    def verify_request(
        self,
        request_id,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
        verification_note=None
    ):
        # 1. Validate actor context and tenant scope.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if actor_context.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER
        }:
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 2. Retrieve request within tenant.
        request = self.record_repository.get_by_id(
            request_id,
            business_id,
            client_id
        )

        if request is None:
            return {
                "success": False,
                "reason": "request_not_found"
            }

        # 3. Authorize verification.
        self.authorization_policy.authorize_service_request_action(
            actor=actor_context,
            permission=Permission.SERVICE_REQUEST_VERIFY,
            request=request
        )

        # 4. Only submitted requests can be verified.
        if request.status != ServiceRequestStatus.AWAITING_VERIFICATION:
            return {
                "success": False,
                "reason": "invalid_transition",
                "current_status": request.status.value
            }

        # 5. Validate optional verification note.
        if verification_note is not None:
            if (
                not isinstance(verification_note, str)
                or not verification_note.strip()
            ):
                return {
                    "success": False,
                    "reason": "invalid_verification_note"
                }

            verification_note = verification_note.strip()

        # 6. Generate verification timestamp.
        now = datetime.now(timezone.utc)

        # 7. Prepare updated record.
        changes = {
            "status": ServiceRequestStatus.RESOLVED,
            "updated_at": now,

            "verified_at": now,
            "verified_by_id": actor_context.actor_id,
            "verification_note": verification_note,

            "resolved_at": now,
            "resolved_by_id": actor_context.actor_id,
            "resolution_note": verification_note
        }

        updated_request = request.model_copy(
            update=changes
        )

        # 8. Revalidate domain invariants.
        updated_request = ServiceRequestRecord.model_validate(
            updated_request.model_dump()
        )

        # 9. Persist updated record.
        self.record_repository.update(
            request,
            updated_request
        )

        # 10. Record successful verification and resolution.
        self.activity_log_service.log_activity(
            business_id=updated_request.business_id,
            client_id=updated_request.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="verification_approved",
            category=ActivityCategory.SERVICE_REQUEST,

            entity_type="service_request",
            entity_id=str(updated_request.request_id),

            description=(
                "Service request verification approved "
                "and request resolved"
            ),

            changes={
                "status": {
                    "old": request.status.value,
                    "new": updated_request.status.value,
                }
            },

            reason=updated_request.verification_note,

            metadata={
                "verified_by_id": updated_request.verified_by_id,
                "verified_at": updated_request.verified_at.isoformat(),
                "verification_note": updated_request.verification_note,

                "room_id": (
                    str(updated_request.room_id)
                    if updated_request.room_id else None
                ),
                "location_id": (
                    str(updated_request.location_id)
                    if updated_request.location_id else None
                ),
            },
        )

        return {
            "success": True,
            "request": serialize_service_request(
                updated_request,
                self.room_service,
                self.location_service,
                actor_context=actor_context
            )
        }



    def list_domain_request_activities(
        self,
        request_id: UUID,
        business_id: str,
        client_id: str,
        *,
        actor_context: ActorContext,
    ):
        """
        Retrieve activity history for a service request.

        Only authorized staff and tenant members can access
        internal service-request activity history.
        """

        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        # Guest activity history is not exposed through
        # the manager/staff history endpoint.
        if actor_context.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER,
        }:
            raise AuthorizationError()

        # Validate authorization and tenant association.
        self.authorization_policy.authorize_service_request_listing(
            actor=actor_context,
            business_id=business_id,
            client_id=client_id,
        )

        # Confirm that the requested entity exists within this tenant.
        tenant_requests = self.record_repository.list_by_tenant(
            business_id,
            client_id,
        )

        request_exists = any(
            record.request_id == request_id
            for record in tenant_requests
        )

        if not request_exists:
            raise ValueError("Service request not found.")

        # Retrieve only activities belonging to this request
        # and this tenant.
        return self.activity_log_service.list_entity_activities(
            business_id=business_id,
            client_id=client_id,
            entity_type="service_request",
            entity_id=str(request_id),
        )




    def reject_verification(
        self,
        request_id,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
        rework_reason
    ):
        # 1. Validate actor context and tenant scope.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if actor_context.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER
        }:
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 2. Retrieve request within tenant.
        request = self.record_repository.get_by_id(
            request_id,
            business_id,
            client_id
        )

        if request is None:
            return {
                "success": False,
                "reason": "request_not_found"
            }

        # 3. Authorize rejection.
        self.authorization_policy.authorize_service_request_action(
            actor=actor_context,
            permission=Permission.SERVICE_REQUEST_REJECT,
            request=request
        )

        # 4. Only requests awaiting verification can be rejected.
        if request.status != ServiceRequestStatus.AWAITING_VERIFICATION:
            return {
                "success": False,
                "reason": "invalid_transition",
                "current_status": request.status.value
            }

        # 5. Validate rework reason.
        if (
            not isinstance(rework_reason, str)
            or not rework_reason.strip()
        ):
            return {
                "success": False,
                "reason": "rework_reason_required"
            }

        rework_reason = rework_reason.strip()

        # 6. Generate timestamp.
        now = datetime.now(timezone.utc)

        # 7. Prepare updated record.
        changes = {
            "status": ServiceRequestStatus.IN_PROGRESS,
            "updated_at": now,

            "rework_requested_at": now,
            "rework_requested_by_id": actor_context.actor_id,
            "rework_reason": rework_reason
        }

        # 8. Construct immutable record.
        updated_request = request.model_copy(
            update=changes
        )

        updated_request = ServiceRequestRecord.model_validate(
            updated_request.model_dump()
        )

        # 9. Persist.
        self.record_repository.update(
            request,
            updated_request
        )

        # 10. Record verification rejection and rework request.
        self.activity_log_service.log_activity(
            business_id=updated_request.business_id,
            client_id=updated_request.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="verification_rejected",
            category=ActivityCategory.SERVICE_REQUEST,

            entity_type="service_request",
            entity_id=str(updated_request.request_id),

            description="Verification rejected; rework requested",

            changes={
                "status": {
                    "old": request.status.value,
                    "new": updated_request.status.value,
                }
            },

            reason=updated_request.rework_reason,

            metadata={
                "rejected_by_id": updated_request.rework_requested_by_id,
                "rework_requested_at": (
                    updated_request.rework_requested_at.isoformat()
                ),
                "room_id": (
                    str(updated_request.room_id)
                    if updated_request.room_id else None
                ),
                "location_id": (
                    str(updated_request.location_id)
                    if updated_request.location_id else None
                ),
            },
        )

        return {
            "success": True,
            "request": serialize_service_request(
                updated_request,
                self.room_service,
                self.location_service,
                actor_context=actor_context
            )
        }





    def cancel_domain_request(
        self,
        request_id,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
        cancellation_reason
    ):
        # 1. Validate the cancellation reason.
        if (
            not isinstance(cancellation_reason, str)
            or not cancellation_reason.strip()
        ):
            return {
                "success": False,
                "reason": "invalid_cancellation_reason"
            }

        # 2. Validate the actor context and tenant scope.
        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        if actor_context.actor_type not in {
            ActivityActorType.STAFF,
            ActivityActorType.TENANT_MEMBER
        }:
            raise AuthorizationError()

        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        # 3. Retrieve the request within its tenant.
        request = self.record_repository.get_by_id(
            request_id,
            business_id,
            client_id
        )

        if request is None:
            return {
                "success": False,
                "reason": "request_not_found"
            }

        # 4. Define allowed cancellation states.
        cancellable_statuses = {
            ServiceRequestStatus.PENDING,
            ServiceRequestStatus.IN_PROGRESS,
            ServiceRequestStatus.AWAITING_VERIFICATION
        }



        # 5. Authorize the cancellation.
        self.authorization_policy.authorize_service_request_action(
            actor=actor_context,
            permission=Permission.SERVICE_REQUEST_CANCEL,
            request=request
        )

        if request.status not in cancellable_statuses:
            return {
                "success": False,
                "reason": "invalid_transition",
                "current_status": request.status.value
            }

        # 6. Prepare cancellation metadata.
        now = datetime.now(timezone.utc)

        changes = {
            "status": ServiceRequestStatus.CANCELLED,
            "updated_at": now,
            "cancelled_at": now,
            "cancelled_by_type": actor_context.actor_type,
            "cancelled_by_id": actor_context.actor_id,
            "cancellation_reason": cancellation_reason.strip()
        }

        # 7. Construct and validate the immutable record.
        updated_request = request.model_copy(update=changes)

        updated_request = ServiceRequestRecord.model_validate(
            updated_request.model_dump()
        )

        # 8. Persist the updated record.
        self.record_repository.update(
            request,
            updated_request
        )

        # 9. Record successful cancellation.
        self.activity_log_service.log_activity(
            business_id=updated_request.business_id,
            client_id=updated_request.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="cancelled",
            category=ActivityCategory.SERVICE_REQUEST,

            entity_type="service_request",
            entity_id=str(updated_request.request_id),

            description="Service request cancelled",

            changes={
                "status": {
                    "old": request.status.value,
                    "new": updated_request.status.value,
                }
            },

            reason=updated_request.cancellation_reason,

            metadata={
                "room_id": (
                    str(updated_request.room_id)
                    if updated_request.room_id else None
                ),
                "location_id": (
                    str(updated_request.location_id)
                    if updated_request.location_id else None
                ),
                "cancelled_at": updated_request.cancelled_at.isoformat(),
                "cancelled_by_type": updated_request.cancelled_by_type.value,
                "cancelled_by_id": updated_request.cancelled_by_id,
            },
        )

        return {
            "success": True,
            "request": serialize_service_request(
                updated_request,
                self.room_service,
                self.location_service,
                actor_context=actor_context
            )
        }






    def update_domain_status(
        self,
        request_id,
        new_status,
        business_id,
        client_id,
        *,
        actor_context: ActorContext,
        ):
        # 1. Validate the requested status.
        try:
            new_status = ServiceRequestStatus(new_status)
        except ValueError:
            return {
                "success": False,
                "reason": "invalid_status"
            }

        # 2. Retrieve the record within its tenant.
        request = self.record_repository.get_by_id(
            request_id,
            business_id,
            client_id
        )

        if request is None:
            return {
                "success": False,
                "reason": "request_not_found"
            }

        # 3. Define ordinary domain transitions.
        valid_transitions = {
            ServiceRequestStatus.PENDING: [
                ServiceRequestStatus.IN_PROGRESS
            ],
            ServiceRequestStatus.IN_PROGRESS: [],
            ServiceRequestStatus.AWAITING_VERIFICATION: [],
            ServiceRequestStatus.RESOLVED: [],
            ServiceRequestStatus.CANCELLED: []
        }

        allowed_statuses = valid_transitions.get(
            request.status,
            []
        )

        if new_status not in allowed_statuses:
            return {
                "success": False,
                "reason": "invalid_transition",
                "current_status": request.status.value
            }

        # 4. Determine the permission required for this transition.
        transition_permissions = {
            ServiceRequestStatus.IN_PROGRESS:
                Permission.SERVICE_REQUEST_UPDATE,

            ServiceRequestStatus.RESOLVED:
                Permission.SERVICE_REQUEST_RESOLVE,
        }

        required_permission = transition_permissions.get(new_status)

        if required_permission is None:
            raise AuthorizationError()

        # 5. Authorize the operation.
        self.authorization_policy.authorize_service_request_action(
            actor=actor_context,
            permission=required_permission,
            request=request,
        )

        # 6. Prepare the updated record.
        now = datetime.now(timezone.utc)

        updated_request = request.model_copy(
            update={
                "status": new_status,
                "updated_at": now
            }
        )

        # 7. Revalidate the immutable record.
        updated_request = ServiceRequestRecord.model_validate(
            updated_request.model_dump()
        )

        # 8. Persist the updated record.
        self.record_repository.update(
            request,
            updated_request
        )

        # 9. Record the successful status transition.
        self.activity_log_service.log_activity(
            business_id=updated_request.business_id,
            client_id=updated_request.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,
            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,
            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,
            action="status_changed",
            category=ActivityCategory.SERVICE_REQUEST,

            entity_type="service_request",
            entity_id=str(updated_request.request_id),

            description="Service request status changed",

            changes={
                "status": {
                    "old": request.status.value,
                    "new": updated_request.status.value,
                }
            },

            metadata={
                "room_id": (
                    str(updated_request.room_id)
                    if updated_request.room_id else None
                ),
                "location_id": (
                    str(updated_request.location_id)
                    if updated_request.location_id else None
                ),
                "request_type": updated_request.request_type,
            },
        )

        return {
            "success": True,
            "request": serialize_service_request(
                updated_request,
                self.room_service,
                self.location_service,
                actor_context=actor_context
            )
        }


    def _validate_parent_request(
        self,
        parent_request_id,
        business_id,
        client_id
    ):
        if parent_request_id is None:
            return None

        parent = self.record_repository.get_by_id(
            parent_request_id,
            business_id,
            client_id
        )

        if parent is None:
            raise ValueError(
                "Parent service request does not exist for this client"
            )

        return parent





def serialize_service_request(
    record,
    room_service,
    location_service,
    *,
    actor_context: ActorContext,
):
    """
    Convert a ServiceRequestRecord into the
    frontend-compatible dictionary representation.
    """

    room_number = None
    location_name = None

    if record.room_id is not None:

        room = room_service.get_room_by_id(
            record.room_id,
            record.business_id,
            record.client_id,
            actor_context=actor_context
        )

        if room is None:
            raise ValueError(
                f"Room associated with request {record.request_id} "
                "could not be found"
            )

        room_number = room.room_number

    elif record.location_id is not None:

        location = location_service.get_location_for_service_request(
            record.location_id,
            record.business_id,
            record.client_id
        )

        if location is None:
            raise ValueError(
                f"Location associated with request {record.request_id} "
                "could not be found"
            )

        location_name = location.name

    else:
        raise ValueError(
            f"Request {record.request_id} has no valid target"
        )

    status_mapping = {
        ServiceRequestStatus.PENDING: "pending",
        ServiceRequestStatus.IN_PROGRESS: "in_progress",
        ServiceRequestStatus.AWAITING_VERIFICATION: "awaiting_verification",
        ServiceRequestStatus.RESOLVED: "completed",
        ServiceRequestStatus.CANCELLED: "cancelled"
    }

    return {
        "request_id": str(record.request_id),
        "room": room_number,
        "location": location_name,
        "request": record.request_type,
        "business_id": record.business_id,
        "client_id": record.client_id,
        "quantity": record.quantity,
        "unit": record.unit,
        "display_text": record.display_text,
        "status": status_mapping[record.status],
        "time": record.created_at.strftime("%I:%M %p"),
        "category": record.category,
        "description": record.description,
        "created_at": record.created_at.isoformat(),

    }



# def get_all_requests(business_id, client_id):

#     return service_request_service.list_requests(
#         business_id,
#         client_id
#     )


# def get_all_domain_requests(business_id, client_id):

#     return service_request_service.list_domain_requests(
#         business_id,
#         client_id
#     )

# def update_domain_request_status(
#     request_id,
#     new_status,
#     business_id,
#     client_id
# ):
#     return service_request_service.update_domain_status(
#         request_id,
#         new_status,
#         business_id,
#         client_id
#     )


# def update_request_status(
#     request_id,
#     new_status,
#     business_id,
#     client_id
# ):

#     return service_request_service.update_status(
#         request_id,
#         new_status,
#         business_id,
#         client_id
#     )



from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
    field_validator,
    AliasChoices,
)


# --------------------------------------------------
# ENUMS
# --------------------------------------------------

class ServiceRequestStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    AWAITING_VERIFICATION = "awaiting_verification"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"


class RequestPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class PrioritySource(str, Enum):
    SYSTEM = "system"
    MANAGER_OVERRIDE = "manager_override"


class RequestActorType(str, Enum):
    GUEST = "guest"
    STAFF = "staff"
    #PLATFORM_ADMIN = "platform_admin"
    SYSTEM = "system"


# ------------------------------------------
# TEMPORARY DEVELOPMENT ACTOR
# ------------------------------------------

DEVELOPMENT_ACTOR_TYPE = RequestActorType.SYSTEM

DEVELOPMENT_ACTOR_ID = "system:development"


def get_development_actor():

    return {
        "created_by_type": DEVELOPMENT_ACTOR_TYPE,
        "created_by_id": DEVELOPMENT_ACTOR_ID
    }

# --------------------------------------------------
# CREATE INPUT
# --------------------------------------------------

class ServiceRequestCreate(BaseModel):
    """
    Input for creating a ServiceRequest.

    Tenant and creator identity are intentionally excluded.
    They are obtained from trusted backend context.
    """

    model_config = ConfigDict(extra="forbid")

    #room_id: Optional[UUID] = None


    # Temporary compatibility field for the existing
    # React frontend. Resolve this to room_id in the service.
    room_number: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=30,
        validation_alias=AliasChoices("room_number", "room")
    )

    location_id: Optional[UUID] = None


    location_details: Optional[str] = Field(
        default=None,
        max_length=300
    )

    category: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=100
    )

    request_type: str = Field(
        min_length=1,
        max_length=100,
        validation_alias=AliasChoices("request_type", "request")
    )

    description: Optional[str] = Field(
        default=None,
        max_length=1000
    )

    # Temporary compatibility field for existing frontend.
    display_text: Optional[str] = Field(
        default=None,
        max_length=300
    )

    quantity: Optional[int] = Field(
        default=None,
        gt=0
    )

    unit: Optional[str] = Field(
        default=None,
        max_length=50
    )

    parent_request_id: Optional[UUID] = None

    @model_validator(mode="after")
    def validate_request(self):

        # Exactly one primary physical target.
        targets = [
            #self.room_id is not None,
            self.location_id is not None,
            self.room_number is not None,
        ]

        if sum(targets) != 1:
            raise ValueError(
                "Provide exactly one of room_id, "
                "location_id or room_number"
            )

        # Derive category temporarily if older clients
        # do not send it.
        if not self.category:
            self.category = self.request_type

        # Existing frontend sends display_text.
        # Use it as a temporary description fallback.
        if not self.description:
            self.description = (
                self.display_text or self.request_type
            )

        return self


# --------------------------------------------------
# STATUS ACTION INPUT
# --------------------------------------------------

class ServiceRequestStatusUpdate(BaseModel):
    """
    Transitional status-update input.

    Authorization and valid state transitions are
    enforced by ServiceRequestService.
    """

    model_config = ConfigDict(extra="forbid")

    status: ServiceRequestStatus

    resolution_note: Optional[str] = Field(
        default=None,
        max_length=1000
    )

    cancellation_reason: Optional[str] = Field(
        default=None,
        max_length=1000
    )


    @model_validator(mode="after")
    def validate_status_details(self):

        # Resolution details
        if self.status == ServiceRequestStatus.RESOLVED:

            if self.cancellation_reason is not None:
                raise ValueError(
                    "Cancellation reason cannot be supplied "
                    "when resolving a request"
                )

        # Cancellation details
        elif self.status == ServiceRequestStatus.CANCELLED:

            if (
                not self.cancellation_reason
                or not self.cancellation_reason.strip()
            ):
                raise ValueError(
                    "Cancellation requires a valid reason"
                )

            if self.resolution_note is not None:
                raise ValueError(
                    "Resolution note cannot be supplied "
                    "when cancelling a request"
                )

        else:

            if (
                self.resolution_note is not None
                or self.cancellation_reason is not None
            ):
                raise ValueError(
                    "Resolution and cancellation details "
                    "are only valid for terminal actions"
                )

        return self


class LegacyServiceRequestStatusUpdate(BaseModel):
    """
    Temporary PATCH input schema.

    Preserves the existing frontend contract until
    the new ServiceRequest lifecycle is introduced.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    status: str = Field(min_length=1)

# --------------------------------------------------
# PERSISTED ENTITY
# --------------------------------------------------


class ServiceRequestRecord(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    # Identity
    request_id: UUID

    # Tenant ownership
    business_id: str
    client_id: str

    # Primary physical target
    room_id: Optional[UUID] = None
    location_id: Optional[UUID] = None
    location_details: Optional[str] = None

    # Request information
    category: str
    request_type: str
    description: str

    quantity: Optional[int] = Field(default=None, gt=0)
    unit: Optional[str] = None
    display_text: Optional[str] = None

    # Priority
    priority: RequestPriority
    priority_source: PrioritySource

    # Lifecycle
    status: ServiceRequestStatus

    # Creator information
    created_by_type: RequestActorType
    created_by_id: str

    # Timestamps
    created_at: datetime
    updated_at: datetime

    # Resolution information
    resolved_at: Optional[datetime] = None
    resolved_by_id: Optional[str] = None
    resolution_note: Optional[str] = None


        # Verification information

    verification_requested_at: Optional[datetime] = None
    verification_requested_by_id: Optional[str] = None

    verified_at: Optional[datetime] = None
    verified_by_id: Optional[str] = None
    verification_note: Optional[str] = None

    # Rework information

    rework_requested_at: Optional[datetime] = None
    rework_requested_by_id: Optional[str] = None
    rework_reason: Optional[str] = None

    # Cancellation information
    cancelled_at: Optional[datetime] = None
    cancelled_by_type: Optional[RequestActorType] = None
    cancelled_by_id: Optional[str] = None
    cancellation_reason: Optional[str] = None

    # Follow-up relationship
    parent_request_id: Optional[UUID] = None

    # ------------------------------------------
    # VALIDATION 1: PRIMARY TARGET
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_primary_target(self):

        if (self.room_id is None) == (self.location_id is None):
            raise ValueError(
                "Exactly one of room_id or location_id is required"
            )

        return self

    # ------------------------------------------
    # VALIDATION 2: REQUIRED TEXT
    # ------------------------------------------

    @field_validator(
        "business_id",
        "client_id",
        "created_by_id",
        "category",
        "request_type",
        "description"
    )
    @classmethod
    def validate_non_empty_strings(cls, value):

        if not value.strip():
            raise ValueError("This field cannot be empty")

        return value

    # ------------------------------------------
    # VALIDATION 3: TIMESTAMP CONSISTENCY
    # ------------------------------------------

    @field_validator(
        "created_at",
        "updated_at",
        "verification_requested_at",
        "verified_at",
        "rework_requested_at",
        "resolved_at",
        "resolved_at",
        "cancelled_at"
    )
    @classmethod
    def validate_utc_timestamps(cls, value):

        if value is None:
            return value

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Timestamps must be timezone-aware"
            )

        return value.astimezone(timezone.utc)

    # ------------------------------------------
    # VALIDATION 4: TIMESTAMP ORDER
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_timestamp_order(self):

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at"
            )

        if self.resolved_at and self.resolved_at < self.created_at:
            raise ValueError(
                "resolved_at cannot be earlier than created_at"
            )

        if self.cancelled_at and self.cancelled_at < self.created_at:
            raise ValueError(
                "cancelled_at cannot be earlier than created_at"
            )

        if (
            self.verification_requested_at
            and self.verification_requested_at < self.created_at
        ):
            raise ValueError(
                "verification_requested_at cannot be earlier than created_at"
            )

        if (
            self.verified_at
            and self.verification_requested_at
            and self.verified_at < self.verification_requested_at
        ):
            raise ValueError(
                "verified_at cannot be earlier than verification_requested_at"
            )



        return self


    @model_validator(mode="after")
    def validate_verification_state(self):

        # A request awaiting verification must have submission metadata.
        if self.status == ServiceRequestStatus.AWAITING_VERIFICATION:

            if not all([
                self.verification_requested_at,
                self.verification_requested_by_id
            ]):
                raise ValueError(
                    "Requests awaiting verification require "
                    "verification submission metadata"
                )

            if self.verified_at or self.verified_by_id:
                raise ValueError(
                    "Requests awaiting verification cannot "
                    "contain verification completion metadata"
                )

        # A verified request must have submission and approval metadata.
        if self.status == ServiceRequestStatus.RESOLVED:

            if not all([
                self.verification_requested_at,
                self.verification_requested_by_id,
                self.verified_at,
                self.verified_by_id
            ]):
                raise ValueError(
                    "Resolved requests require verification "
                    "submission and approval metadata"
                )

        # Verification completion fields must appear together.
        if bool(self.verified_at) != bool(self.verified_by_id):
            raise ValueError(
                "verified_at and verified_by_id must be provided together"
            )

        # Verification submission fields must appear together.
        if (
            bool(self.verification_requested_at)
            != bool(self.verification_requested_by_id)
        ):
            raise ValueError(
                "Verification submission timestamp and actor "
                "must be provided together"
            )

        # Rework fields must appear together.
        if any([
            self.rework_requested_at,
            self.rework_requested_by_id,
            self.rework_reason
        ]) and not all([
            self.rework_requested_at,
            self.rework_requested_by_id,
            self.rework_reason
        ]):
            raise ValueError(
                "Rework requires timestamp, actor and reason"
            )

        return self

    # ------------------------------------------
    # VALIDATION 5: RESOLUTION CONSISTENCY
    # ------------------------------------------

    @model_validator(mode="after")
    def validate_resolution_state(self):

        if self.status == ServiceRequestStatus.RESOLVED:

            if not self.resolved_at or not self.resolved_by_id:
                raise ValueError(
                    "Resolved requests require resolved_at "
                    "and resolved_by_id"
                )

            if self.cancelled_at or self.cancelled_by_id:
                raise ValueError(
                    "Resolved requests cannot contain cancellation data"
                )

        elif any([
            self.resolved_at,
            self.resolved_by_id,
            self.resolution_note
        ]):

            raise ValueError(
                "Resolution fields are only valid for resolved requests"
            )

        return self

    # ------------------------------------------
    # VALIDATION 6: CANCELLATION CONSISTENCY
    # ------------------------------------------


    @model_validator(mode="after")
    def validate_cancellation_state(self):

        if self.status == ServiceRequestStatus.CANCELLED:

            if not all([
                self.cancelled_at,
                self.cancelled_by_type,
                self.cancelled_by_id,
                self.cancellation_reason
            ]):
                raise ValueError(
                    "Cancelled requests require cancellation "
                    "timestamp, actor and reason"
                )

            if not self.cancelled_by_id.strip():
                raise ValueError(
                    "Cancellation actor ID cannot be empty"
                )

            if not self.cancellation_reason.strip():
                raise ValueError(
                    "Cancellation reason cannot be empty"
                )

            if self.resolved_at or self.resolved_by_id:
                raise ValueError(
                    "Cancelled requests cannot contain resolution data"
                )

        elif any([
            self.cancelled_at,
            self.cancelled_by_type,
            self.cancelled_by_id,
            self.cancellation_reason
        ]):

            raise ValueError(
                "Cancellation fields are only valid for cancelled requests"
            )

        return self











class InMemoryServiceRequestRecordRepository:
    """
    Stores immutable ServiceRequestRecord domain objects.

    This repository handles storage and retrieval only.
    Business lifecycle rules belong in ServiceRequestService.
    """

    def __init__(self, storage=None):
        self.storage = storage if storage is not None else []

    def add(self, request: ServiceRequestRecord):
        """
        Store a new ServiceRequestRecord.
        """

        if not isinstance(request, ServiceRequestRecord):
            raise TypeError("request must be a ServiceRequestRecord")

        request_id = request.request_id

        if any(
            item.request_id == request_id
            for item in self.storage
        ):
            raise ValueError("Duplicate request ID")

        self.storage.append(request)

        return request



    def get_by_id(
        self,
        request_id,
        business_id,
        client_id
    ):
        """Retrieve a request within its tenant."""

        for request in self.storage:
            if (
                request.request_id == request_id
                and request.business_id == business_id
                and request.client_id == client_id
            ):
                return request

        return None


    def list_by_tenant(self, business_id, client_id):
        return [
            request
            for request in self.storage
            if (
                request.business_id == business_id
                and request.client_id == client_id
            )
        ]




    def list_by_creator(
        self,
        business_id,
        client_id,
        created_by_type,
        created_by_id,
    ):
        """Retrieve requests created by a specific actor within one tenant."""

        return [
            request
            for request in self.storage
            if (
                request.business_id == business_id
                and request.client_id == client_id
                and request.created_by_type == created_by_type
                and request.created_by_id == created_by_id
            )
        ]



    def update(self, request, updated_request):

        if not isinstance(request, ServiceRequestRecord):
            raise TypeError("Expected a ServiceRequestRecord instance")

        if not isinstance(updated_request, ServiceRequestRecord):
            raise TypeError("Expected a ServiceRequestRecord instance")

        if request not in self.storage:
            raise ValueError("Request does not exist in repository")

        if (
            request.request_id != updated_request.request_id
            or request.business_id != updated_request.business_id
            or request.client_id != updated_request.client_id
        ):
            raise ValueError("Request identity cannot be changed")

        index = self.storage.index(request)
        self.storage[index] = updated_request

        return updated_request



