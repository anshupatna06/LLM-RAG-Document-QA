
from datetime import datetime, timezone
from uuid import uuid4, UUID
from agent.actor_context import ActorContext
from agent.permissions import Permission
from agent.authorization_service import AuthorizationError
from agent.activity_logs import (
    ActivityActorType,
    ActivityCategory,
)
from agent.operational_tasks import OperationalTaskStatus

from agent.work_assignments import (
    WorkAssignmentRecord,
    WorkAssignmentStatus,
)

class WorkAssignmentService:

    def __init__(
        self,
        repository,
        operational_task_service,
        activity_log_service,
        staff_service,
        assignment_authorization_policy,
    ):
        self.repository = repository
        self.operational_task_service = operational_task_service
        self.activity_log_service = activity_log_service
        self.staff_service = staff_service
        self.assignment_authorization_policy = assignment_authorization_policy

    # --------------------------------------------------
    # TENANT VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_required_string(value, field_name):

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} cannot be empty")

        return value.strip()



    def _validate_active_staff(
        self,
        *,
        staff_id: str,
        business_id: str,
        client_id: str,
    ):
        staff = self.staff_service.get_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        if staff is None:
            raise ValueError("Staff member not found")

        if not staff.is_active:
            raise ValueError("Cannot assign inactive staff")

        return staff



    def _log_assignment_activity(
        self,
        *,
        assignment: WorkAssignmentRecord,
        actor_context: ActorContext,
        action: str,
        description: str,
        changes=None,
        reason=None,
        metadata=None,
    ):
        """Record an immutable work-assignment activity."""

        activity_metadata = {
            "task_id": str(assignment.task_id),
            "staff_id": assignment.staff_id,
            "is_lead": assignment.is_lead,
        }

        if metadata:
            activity_metadata.update(metadata)

        return self.activity_log_service.log_activity(
            business_id=assignment.business_id,
            client_id=assignment.client_id,

            actor_type=actor_context.actor_type,
            actor_id=actor_context.actor_id,

            user_id=actor_context.user_id,
            staff_id=actor_context.staff_id,
            platform_admin_id=actor_context.platform_admin_id,
            guest_session_id=actor_context.guest_session_id,

            tenant_membership_id=actor_context.tenant_membership_id,
            tenant_membership_role=actor_context.tenant_membership_role,

            action=action,
            category=ActivityCategory.WORK_ASSIGNMENT,

            entity_type="work_assignment",
            entity_id=str(assignment.assignment_id),

            description=description,
            changes=changes,
            reason=reason,
            metadata=activity_metadata,
        )



    def _get_authorized_assignment(
        self,
        *,
        assignment_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        permission: Permission,
    ):
        """Retrieve and authorize access to an assignment."""

        if not isinstance(assignment_id, UUID):
            raise ValueError("assignment_id must be a valid UUID")

        business_id = self._validate_required_string(
            business_id,
            "business_id",
        )

        client_id = self._validate_required_string(
            client_id,
            "client_id",
        )

        assignment = self.repository.get_by_id(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
        )

        if assignment is None:
            raise ValueError("Work assignment not found")

        task = self.operational_task_service.get_task(
            task_id=assignment.task_id,
            business_id=business_id,
            client_id=client_id,
        )

        self.assignment_authorization_policy.authorize_assignment_action(
            actor=actor_context,
            permission=permission,
            task=task,
        )

        # A staff member can update their own assignment,
        # not another employee's assignment.
        if actor_context.actor_type == ActivityActorType.STAFF:

            if actor_context.staff_id != assignment.staff_id:
                raise AuthorizationError()

        return assignment, task

    # --------------------------------------------------
    # ASSIGN STAFF TO OPERATIONAL TASK
    # --------------------------------------------------

    def assign_staff(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        staff_id: str,
        actor_context:ActorContext,
    ) -> WorkAssignmentRecord:

        # 1. Validate identifiers.

        business_id = self._validate_required_string(
            business_id,
            "business_id",
        )

        client_id = self._validate_required_string(
            client_id,
            "client_id",
        )

        staff_id = self._validate_required_string(
            staff_id,
            "staff_id",
        )

        

        if not isinstance(task_id, UUID):
            raise ValueError("task_id must be a valid UUID")

        

        # 2. Retrieve the operational task within its tenant.

        task = self.operational_task_service.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )


        self.assignment_authorization_policy.authorize_assignment_action(
            actor=actor_context,
            permission=Permission.WORK_ASSIGNMENT_ASSIGN,
            task=task,
        )

        # 3. Reject assignments to terminal tasks.

        if task.status in (
            OperationalTaskStatus.AWAITING_VERIFICATION,
            OperationalTaskStatus.COMPLETED,
            OperationalTaskStatus.CANCELLED,
        ):
            raise ValueError(
                "Cannot assign staff to a terminal task"
            )


        # 4. Validate that staff exists and is active.

        self._validate_active_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        # 5. Retrieve all assignment records for this task.

        assignments = self.repository.list_by_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        # 6. Identify currently active assignments.

        active_assignments = [
            assignment
            for assignment in assignments
            if assignment.removed_at is None
        ]

        # 7. Prevent duplicate active assignments.

        if any(
            assignment.staff_id == staff_id
            for assignment in active_assignments
        ):
            raise ValueError(
                "Staff member already has an active assignment"
            )

        # 8. Validate existing lead consistency.

        active_leads = [
            assignment
            for assignment in active_assignments
            if assignment.is_lead
        ]

        if active_assignments and len(active_leads) != 1:
            raise ValueError(
                "Active assignments must have exactly one lead"
            )

        # 9. Determine lead responsibility.

        is_lead = len(active_assignments) == 0

        # 10. Construct a new validated assignment record.

        now = datetime.now(timezone.utc)

        assignment = WorkAssignmentRecord(
            assignment_id=uuid4(),
            business_id=business_id,
            client_id=client_id,
            task_id=task_id,
            staff_id=staff_id,
            is_lead=is_lead,
            assigned_by_id=actor_context.actor_id,
            assigned_at=now,
            created_at=now,
            updated_at=now,
        )

        # 11. Persist the assignment.

        saved_assignment = self.repository.add(assignment)

        # 12. Record the activity.
        self._log_assignment_activity(
            assignment=saved_assignment,
            actor_context=actor_context,
            action="assigned",
            description="Staff assigned to operational task",
        )

        return saved_assignment



    
    # --------------------------------------------------
    # GET ASSIGNMENTS BY OPERATIONAL TASK
    # --------------------------------------------------

    # def get_task_assignments(
    #     self,
    #     *,
    #     task_id: UUID,
    #     business_id: str,
    #     client_id: str,
    # ) -> list[WorkAssignmentRecord]:

    #     if not isinstance(task_id, UUID):
    #         raise ValueError("task_id must be a valid UUID")

    #     business_id = self._validate_required_string(
    #         business_id,
    #         "business_id",
    #     )

    #     client_id = self._validate_required_string(
    #         client_id,
    #         "client_id",
    #     )

    #     return self.repository.list_by_task(
    #         task_id=task_id,
    #         business_id=business_id,
    #         client_id=client_id,
    #     )

    def get_task_assignments(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
    ) -> list[WorkAssignmentRecord]:

        if not isinstance(task_id, UUID):
            raise ValueError("task_id must be a valid UUID")

        business_id = self._validate_required_string(
            business_id,
            "business_id",
        )

        client_id = self._validate_required_string(
            client_id,
            "client_id",
        )

        if not isinstance(actor_context, ActorContext):
            raise AuthorizationError()

        # Resolve the task inside the tenant before authorizing access
        # to its assignment collection.
        task = self.operational_task_service.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        self.assignment_authorization_policy.authorize_assignment_action(
            actor=actor_context,
            permission=Permission.WORK_ASSIGNMENT_VIEW,
            task=task,
        )

        # Staff may view assignment details only for tasks in their
        # own department. Tenant members are governed by the policy's
        # centralized role and tenant checks.
        if actor_context.actor_type == ActivityActorType.STAFF:
            staff = self.staff_service.get_staff(
                staff_id=actor_context.staff_id,
                business_id=business_id,
                client_id=client_id,
            )

            if (
                staff is None
                or not staff.is_active
                or staff.department_id != task.department_id
            ):
                raise AuthorizationError()

        assignments = self.repository.list_by_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        return sorted(
            assignments,
            key=lambda assignment: assignment.assigned_at,
        )

    # --------------------------------------------------
    # GET ASSIGNMENTS BY STAFF MEMBER
    # --------------------------------------------------

    def get_staff_assignments(
        self,
        *,
        staff_id: str,
        business_id: str,
        client_id: str,
    ) -> list[WorkAssignmentRecord]:

        staff_id = self._validate_required_string(
            staff_id,
            "staff_id",
        )

        business_id = self._validate_required_string(
            business_id,
            "business_id",
        )

        client_id = self._validate_required_string(
            client_id,
            "client_id",
        )

        return self.repository.list_by_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )




    def get_my_work_items(
        self,
        *,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
    ):
        """
        Return active assignments and their parent tasks
        for the authenticated staff member only.
        """

        if not isinstance(actor_context, ActorContext):
            raise TypeError("actor_context must be an ActorContext")

        business_id = self._validate_required_string(
            business_id,
            "business_id",
        )
        client_id = self._validate_required_string(
            client_id,
            "client_id",
        )

        # This endpoint is exclusively for staff actors.
        if actor_context.actor_type != ActivityActorType.STAFF:
            raise AuthorizationError()

        if not actor_context.staff_id:
            raise AuthorizationError()

        # Verify that the trusted actor belongs to the requested tenant.
        if (
            actor_context.business_id != business_id
            or actor_context.client_id != client_id
        ):
            raise AuthorizationError()

        staff_id = self._validate_required_string(
            actor_context.staff_id,
            "staff_id",
        )

        assignments = self.repository.list_by_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        work_items = []

        for assignment in assignments:

            # Removed assignments are no longer part of this staff member's
            # active workspace. Completed but active assignments remain visible.
            if assignment.removed_at is not None:
                continue

            if assignment.staff_id != staff_id:
                raise AuthorizationError()

            task = self.operational_task_service.get_task(
                task_id=assignment.task_id,
                business_id=business_id,
                client_id=client_id,
            )

            self.assignment_authorization_policy.authorize_assignment_action(
                actor=actor_context,
                permission=Permission.WORK_ASSIGNMENT_VIEW,
                task=task,
            )

            work_items.append({
                "assignment": assignment,
                "task": task,
            })

        return work_items



    def start_assignment(
        self,
        *,
        assignment_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
    ) -> WorkAssignmentRecord:

        # 1. Retrieve and authorize the assignment.

        print(
            "[DEBUG] Staff assignment actor:",
            actor_context.actor_type,
            actor_context.staff_id,
        )
        print("[DEBUG] Assignment ID:", assignment_id)
        

        print("[DEBUG] Checking WORK_ASSIGNMENT_UPDATE")


        assignment, task = self._get_authorized_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.WORK_ASSIGNMENT_UPDATE,
        )
        print(
            "[DEBUG] Assigned staff:",
            assignment.staff_id,
        )
        print("[DEBUG] Parent task:", task.task_id)

        print("[DEBUG] Assignment authorization passed")


        # 2. Validate assignment lifecycle.

        if assignment.removed_at is not None:
            raise ValueError(
                "Removed assignments cannot be started"
            )

        if assignment.status != WorkAssignmentStatus.ASSIGNED:
            raise ValueError(
                "Only assigned work can be started"
            )

        if task.status in (
            OperationalTaskStatus.AWAITING_VERIFICATION,
            OperationalTaskStatus.COMPLETED,
            OperationalTaskStatus.CANCELLED,
        ):
            raise ValueError(
                "Cannot start an assignment for a task that "
                "is awaiting verification or is terminal"
            )

        # 3. Construct a validated updated record.

        now = datetime.now(timezone.utc)

        updated_assignment = WorkAssignmentRecord.model_validate({
            **assignment.model_dump(),
            "status": WorkAssignmentStatus.IN_PROGRESS,
            "started_at": now,
            "updated_at": now,
        })

        # 4. Persist.

        saved_assignment = self.repository.update(
            assignment,
            updated_assignment,
        )

        print("[DEBUG] Before parent task transition")

        # 5. Start the parent task only when it is still OPEN.
        try:
            if task.status == OperationalTaskStatus.OPEN:
                self.operational_task_service.start_task(
                    task_id=task.task_id,
                    business_id=business_id,
                    client_id=client_id,
                    actor_context=actor_context,
                )
                

        except Exception:
            # Restore the assignment if the parent transition fails.
            self.repository.update(
                saved_assignment,
                assignment,
            )
            raise

        print("[DEBUG] Parent task transition passed")

        # 5. Record activity.

        self._log_assignment_activity(
            assignment=saved_assignment,
            actor_context=actor_context,
            action="status_changed",
            description="Staff started assigned work",
            changes={
                "status": {
                    "old": assignment.status.value,
                    "new": saved_assignment.status.value,
                }
            },
            metadata={
                "started_at": now.isoformat(),
            },
        )

        return saved_assignment



    def complete_assignment(
        self,
        *,
        assignment_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
        completion_note: str | None = None,
    ) -> WorkAssignmentRecord:

        # 1. Retrieve and authorize the assignment.

        assignment, task = self._get_authorized_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.WORK_ASSIGNMENT_UPDATE,
        )

        # 2. Validate lifecycle.

        if assignment.removed_at is not None:
            raise ValueError(
                "Removed assignments cannot be completed"
            )

        if assignment.status != WorkAssignmentStatus.IN_PROGRESS:
            raise ValueError(
                "Only in-progress assignments can be completed"
            )

        if task.status in (
            OperationalTaskStatus.AWAITING_VERIFICATION,
            OperationalTaskStatus.COMPLETED,
            OperationalTaskStatus.CANCELLED,
        ):
            raise ValueError(
                "Cannot complete an assignment for a task that "
                "is awaiting verification or is terminal"
            )

        if completion_note is not None:
            if not completion_note.strip():
                raise ValueError(
                    "Completion note cannot contain only whitespace"
                )

            completion_note = completion_note.strip()

        # 3. Construct a validated updated record.

        now = datetime.now(timezone.utc)

        updated_assignment = WorkAssignmentRecord.model_validate({
            **assignment.model_dump(),
            "status": WorkAssignmentStatus.COMPLETED,
            "completed_at": now,
            "completed_by_id": actor_context.actor_id,
            "completion_note": completion_note,
            "updated_at": now,
        })

                # 4. Persist this staff member's completed assignment.
        saved_assignment = self.repository.update(
            assignment,
            updated_assignment,
        )

        try:
            # 5. Retrieve all assignments belonging to this task.
            task_assignments = self.repository.list_by_task(
                task_id=task.task_id,
                business_id=business_id,
                client_id=client_id,
            )

            # Removed assignments must not block task completion.
            active_assignments = [
                item
                for item in task_assignments
                if item.removed_at is None
            ]

            if not active_assignments:
                raise ValueError(
                    "Cannot complete a task without active assignments"
                )

            # 6. Check whether every active assignment is completed.
            all_assignments_completed = all(
                item.status == WorkAssignmentStatus.COMPLETED
                for item in active_assignments
            )

            # 7. Synchronize the parent only when all active
            # assignments have completed their work.
            if all_assignments_completed:

                if task.requires_verification:
                    self.operational_task_service.submit_for_verification(
                        task_id=task.task_id,
                        business_id=business_id,
                        client_id=client_id,
                        actor_context=actor_context,
                    )

                else:
                    self.operational_task_service.complete_task(
                        task_id=task.task_id,
                        business_id=business_id,
                        client_id=client_id,
                        actor_context=actor_context,
                    )

        except Exception:
            # Restore the assignment if parent synchronization fails.
            self.repository.update(
                saved_assignment,
                assignment,
            )
            raise

        # 8. Record this assignment's completion activity.
        self._log_assignment_activity(
            assignment=saved_assignment,
            actor_context=actor_context,
            action="status_changed",
            description="Staff completed assigned work",
            changes={
                "status": {
                    "old": assignment.status.value,
                    "new": saved_assignment.status.value,
                }
            },
            reason=completion_note,
            metadata={
                "completed_at": now.isoformat(),
                "completed_by_id": actor_context.actor_id,
                "completion_note": completion_note,
            },
        )

        return saved_assignment



    # def remove_assignment(
    #     self,
    #     *,
    #     assignment_id: UUID,
    #     business_id: str,
    #     client_id: str,
    #     actor_context:ActorContext,
    # ) -> WorkAssignmentRecord:

    #     if not isinstance(assignment_id, UUID):
    #         raise ValueError("assignment_id must be a valid UUID")

    #     business_id = self._validate_required_string(
    #         business_id, "business_id"
    #     )
    #     client_id = self._validate_required_string(
    #         client_id, "client_id"
    #     )


    #     assignment = self.repository.get_by_id(
    #         assignment_id=assignment_id,
    #         business_id=business_id,
    #         client_id=client_id,
    #     )

        

    #     if assignment is None:
    #         raise ValueError("Work assignment not found")

    #     if (
    #         assignment.business_id != business_id
    #         or assignment.client_id != client_id
    #     ):
    #         raise ValueError("Work assignment not found")

    #     if assignment.removed_at is not None:
    #         raise ValueError("Work assignment has already been removed")

        

    #     task = self.operational_task_service.get_task(
    #         task_id=assignment.task_id,
    #         business_id=business_id,
    #         client_id=client_id,
    #     )

    #     self.assignment_authorization_policy.authorize_assignment_action(
    #         actor=actor_context,
    #         permission=Permission.WORK_ASSIGNMENT_CANCEL,
    #         task=task,
    #     )

    #     task_assignments = self.repository.list_by_task(
    #         task_id=assignment.task_id,
    #         business_id=business_id,
    #         client_id=client_id,
    #     )

    #     active_assignments = [
    #         item for item in task_assignments
    #         if item.removed_at is None
    #     ]

    #     if assignment.is_lead and len(active_assignments) > 1:
    #         raise ValueError(
    #             "Cannot remove the lead while other active assignments exist. "
    #             "Designate another lead first."
    #         )

    #     now = datetime.now(timezone.utc)

    #     updated_assignment = assignment.model_copy(
    #         update={
    #             "removed_at": now,
    #             "updated_at": now,
    #         }
    #     )

    #     saved_assignment = self.repository.update(
    #         assignment,
    #         updated_assignment,
    #     )

    #     self._log_assignment_activity(
    #         assignment=saved_assignment,
    #         actor_context=actor_context,
    #         action="removed",
    #         description="Staff removed from operational task",
    #         metadata={
    #             "was_lead": assignment.is_lead,
    #             "removed_at": saved_assignment.removed_at.isoformat(),
    #         },
    #     )

    #     return saved_assignment

    def remove_assignment(
        self,
        *,
        assignment_id: UUID,
        business_id: str,
        client_id: str,
        actor_context: ActorContext,
    ) -> WorkAssignmentRecord:

        # 1. Retrieve the assignment and authorize the actor.
        assignment, task = self._get_authorized_assignment(
            assignment_id=assignment_id,
            business_id=business_id,
            client_id=client_id,
            actor_context=actor_context,
            permission=Permission.WORK_ASSIGNMENT_CANCEL,
        )

        # 2. Validate assignment lifecycle.
        if assignment.removed_at is not None:
            raise ValueError("Work assignment has already been removed")

        if assignment.status == WorkAssignmentStatus.COMPLETED:
            raise ValueError(
                "Completed assignments cannot be removed. "
                "Preserve completed work history."
            )

        # 3. Protect parent task lifecycle.
        if task.status in (
            OperationalTaskStatus.AWAITING_VERIFICATION,
            OperationalTaskStatus.COMPLETED,
            OperationalTaskStatus.CANCELLED,
        ):
            raise ValueError(
                "Assignments cannot be removed while the task "
                "is awaiting verification or is terminal"
            )

        # 4. Retrieve active assignments.
        task_assignments = self.repository.list_by_task(
            task_id=task.task_id,
            business_id=business_id,
            client_id=client_id,
        )

        active_assignments = [
            item
            for item in task_assignments
            if item.removed_at is None
        ]

        # 5. Preserve the lead assignment rule.
        if assignment.is_lead and len(active_assignments) > 1:
            raise ValueError(
                "Cannot remove the lead while other active assignments exist. "
                "Designate another lead first."
            )

        # 6. Construct the updated record.
        now = datetime.now(timezone.utc)

        updated_assignment = WorkAssignmentRecord.model_validate({
            **assignment.model_dump(),
            "removed_at": now,
            "updated_at": now,
        })

        # 7. Persist removal.
        saved_assignment = self.repository.update(
            assignment,
            updated_assignment,
        )

        # 8. Record activity.
        self._log_assignment_activity(
            assignment=saved_assignment,
            actor_context=actor_context,
            action="removed",
            description="Staff removed from operational task",
            metadata={
                "was_lead": assignment.is_lead,
                "removed_at": saved_assignment.removed_at.isoformat(),
            },
        )

        return saved_assignment




    
    def designate_lead(
        self,
        *,
        task_id: UUID,
        business_id: str,
        client_id: str,
        staff_id: str,
        actor_context:ActorContext,
    ) -> WorkAssignmentRecord:

        # 1. Validate inputs
        if not isinstance(task_id, UUID):
            raise ValueError("task_id must be a valid UUID")

        business_id = self._validate_required_string(
            business_id, "business_id"
        )
        client_id = self._validate_required_string(
            client_id, "client_id"
        )
        staff_id = self._validate_required_string(
            staff_id, "staff_id"
        )
        

        # 2. Retrieve task within tenant boundary
        task = self.operational_task_service.get_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )


        self.assignment_authorization_policy.authorize_assignment_action(
            actor=actor_context,
            permission=Permission.WORK_ASSIGNMENT_DESIGNATE_LEAD,
            task=task,
        )

        if task.status in (
            OperationalTaskStatus.AWAITING_VERIFICATION,
            OperationalTaskStatus.COMPLETED,
            OperationalTaskStatus.CANCELLED,
        ):
            raise ValueError(
                "Cannot designate lead for a terminal task"
            )

        # 3. Retrieve assignment history
        assignments = self.repository.list_by_task(
            task_id=task_id,
            business_id=business_id,
            client_id=client_id,
        )

        active_assignments = [
            assignment
            for assignment in assignments
            if assignment.removed_at is None
        ]

        if not active_assignments:
            raise ValueError("No active assignments found")

        # 4. Validate the active lead invariant
        active_leads = [
            assignment
            for assignment in active_assignments
            if assignment.is_lead
        ]

        if len(active_leads) != 1:
            raise ValueError(
                "Active assignments must have exactly one lead"
            )

        current_lead = active_leads[0]

        # 5. Find the requested staff member's active assignment
        target_assignment = next(
            (
                assignment
                for assignment in active_assignments
                if assignment.staff_id == staff_id
            ),
            None,
        )

        if target_assignment is None:
            raise ValueError(
                "Staff member must have an active assignment"
            )


        # Validate that the assigned staff member still exists
        # and is currently active.

        self._validate_active_staff(
            staff_id=staff_id,
            business_id=business_id,
            client_id=client_id,
        )

        # 6. If already the lead, do nothing
        if target_assignment.assignment_id == current_lead.assignment_id:
            return current_lead

        # 7. Change leadership
        now = datetime.now(timezone.utc)

        updated_previous_lead = current_lead.model_copy(
            update={
                "is_lead": False,
                "updated_at": now,
            }
        )

        updated_new_lead = target_assignment.model_copy(
            update={
                "is_lead": True,
                "updated_at": now,
            }
        )

        self.repository.update(
            current_lead,
            updated_previous_lead,
        )

        saved_new_lead = self.repository.update(
            target_assignment,
            updated_new_lead,
        )

        self._log_assignment_activity(
            assignment=saved_new_lead,
            actor_context=actor_context,
            action="lead_designated",
            description="New lead designated for operational task",
            metadata={
                "previous_lead_staff_id": current_lead.staff_id,
                "previous_lead_assignment_id": str(
                    current_lead.assignment_id
                ),
                "new_lead_staff_id": saved_new_lead.staff_id,
                "new_lead_assignment_id": str(
                    saved_new_lead.assignment_id
                ),
            },
        )

        return saved_new_lead




