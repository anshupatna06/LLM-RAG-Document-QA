
from typing import Optional
from uuid import UUID

from agent.work_assignments import WorkAssignmentRecord


class InMemoryWorkAssignmentRepository:

    def __init__(
        self,
        records: Optional[list[WorkAssignmentRecord]] = None
    ):
        self._records = records if records is not None else []

    # --------------------------------------------------
    # Add assignment
    # --------------------------------------------------

    def add(
        self,
        assignment: WorkAssignmentRecord
    ) -> WorkAssignmentRecord:

        if not isinstance(assignment, WorkAssignmentRecord):
            raise TypeError(
                "Only WorkAssignmentRecord instances can be stored"
            )

        existing = self.get_by_id_unscoped(
            assignment.assignment_id
        )

        if existing is not None:
            raise ValueError(
                f"Assignment with ID {assignment.assignment_id} "
                "already exists"
            )

        self._records.append(assignment)

        return assignment

    # --------------------------------------------------
    # Internal lookup by globally unique assignment ID
    # --------------------------------------------------

    def get_by_id_unscoped(
        self,
        assignment_id: UUID
    ) -> Optional[WorkAssignmentRecord]:

        for record in self._records:

            if record.assignment_id == assignment_id:
                return record

        return None


    
    # --------------------------------------------------
    # Tenant-scoped lookup
    # --------------------------------------------------

    def get_by_id(
        self,
        assignment_id: UUID,
        business_id: str,
        client_id: str
    ) -> Optional[WorkAssignmentRecord]:

        for record in self._records:

            if (
                record.assignment_id == assignment_id
                and record.business_id == business_id
                and record.client_id == client_id
            ):
                return record

        return None


    
    # --------------------------------------------------
    # List assignments by tenant
    # --------------------------------------------------

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str
    ) -> list[WorkAssignmentRecord]:

        return [
            record
            for record in self._records
            if (
                record.business_id == business_id
                and record.client_id == client_id
            )
        ]



    
    # --------------------------------------------------
    # List assignments by operational task
    # --------------------------------------------------

    def list_by_task(
        self,
        task_id: UUID,
        business_id: str,
        client_id: str
    ) -> list[WorkAssignmentRecord]:

        return [
            record
            for record in self._records
            if (
                record.task_id == task_id
                and record.business_id == business_id
                and record.client_id == client_id
            )
        ]


    
    # --------------------------------------------------
    # List assignments by staff member
    # --------------------------------------------------

    def list_by_staff(
        self,
        staff_id: str,
        business_id: str,
        client_id: str
    ) -> list[WorkAssignmentRecord]:

        return [
            record
            for record in self._records
            if (
                record.staff_id == staff_id
                and record.business_id == business_id
                and record.client_id == client_id
            )
        ]


    
    # --------------------------------------------------
    # Update an existing assignment
    # --------------------------------------------------

    def update(
        self,
        assignment: WorkAssignmentRecord,
        updated_assignment: WorkAssignmentRecord
    ) -> WorkAssignmentRecord:

        if not isinstance(assignment, WorkAssignmentRecord):
            raise TypeError(
                "Expected a WorkAssignmentRecord instance"
            )

        if not isinstance(updated_assignment, WorkAssignmentRecord):
            raise TypeError(
                "Expected a WorkAssignmentRecord instance"
            )

        index = next(
            (
                i
                for i, record in enumerate(self._records)
                if (
                    record.assignment_id == assignment.assignment_id
                    and record.business_id == assignment.business_id
                    and record.client_id == assignment.client_id
                )
            ),
            None
        )

        if index is None:
            raise ValueError(
                "Assignment does not exist in repository"
            )

        if (
            updated_assignment.assignment_id != assignment.assignment_id
            or updated_assignment.business_id != assignment.business_id
            or updated_assignment.client_id != assignment.client_id
            or updated_assignment.task_id != assignment.task_id
            or updated_assignment.staff_id != assignment.staff_id
        ):
            raise ValueError(
                "Assignment identity and ownership cannot be changed"
            )

        self._records[index] = updated_assignment

        return updated_assignment




