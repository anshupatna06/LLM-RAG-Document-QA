
from agent.staff import StaffRecord


class InMemoryStaffRepository:

    def __init__(self):
        self._records: dict[str, StaffRecord] = {}


    def _has_active_staff_for_user(
        self,
        user_id: str,
        business_id: str,
        client_id: str,
        exclude_staff_id: str | None = None
    ) -> bool:

        for staff in self._records.values():
            if (
                staff.user_id == user_id
                and staff.business_id == business_id
                and staff.client_id == client_id
                and staff.is_active
                and staff.staff_id != exclude_staff_id
            ):
                return True

        return False

    # -----------------------------------------------
    # ADD
    # -----------------------------------------------

    def add(self, staff: StaffRecord) -> StaffRecord:
        if not isinstance(staff, StaffRecord):
            raise TypeError("staff must be a StaffRecord")

        if staff.staff_id in self._records:
            raise ValueError(
                f"Staff with ID '{staff.staff_id}' already exists"
            )


        # if (
        #     staff.user_id is not None
        #     and staff.is_active
        #     and self._has_active_staff_for_user(
        #         user_id=staff.user_id,
        #         business_id=staff.business_id,
        #         client_id=staff.client_id
        #     )
        # ):
        #     raise ValueError(
        #         "User already has an active Staff record in this tenant"
        #     )

        self._records[staff.staff_id] = staff

        return staff

    # -----------------------------------------------
    # GET BY ID
    # -----------------------------------------------

    def get_by_id(
        self,
        staff_id: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord | None:

        staff = self._records.get(staff_id)

        if staff is None:
            return None

        if (
            staff.business_id != business_id
            or staff.client_id != client_id
        ):
            return None

        return staff



    def get_active_by_user_and_tenant(
        self,
        user_id: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord | None:

        for staff in self._records.values():
            if (
                staff.user_id == user_id
                and staff.business_id == business_id
                and staff.client_id == client_id
                and staff.is_active
            ):
                return staff

        return None

    # -----------------------------------------------
    # GET BY EMAIL
    # -----------------------------------------------

    def get_by_email(
        self,
        email: str,
        business_id: str,
        client_id: str
    ) -> StaffRecord | None:

        normalized_email = email.strip().lower()

        for staff in self._records.values():
            if (
                staff.email == normalized_email
                and staff.business_id == business_id
                and staff.client_id == client_id
            ):
                return staff

        return None

    # -----------------------------------------------
    # LIST BY TENANT
    # -----------------------------------------------

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str
    ) -> list[StaffRecord]:

        return [
            staff
            for staff in self._records.values()
            if (
                staff.business_id == business_id
                and staff.client_id == client_id
            )
        ]

    def list_by_user(
        self,
        user_id: str,
    ) -> list[StaffRecord]:

        return [
            staff
            for staff in self._records.values()
            if staff.user_id == user_id
        ]

    # -----------------------------------------------
    # LIST BY DEPARTMENT
    # -----------------------------------------------

    def list_by_department(
        self,
        department_id,
        business_id: str,
        client_id: str
    ) -> list[StaffRecord]:

        return [
            staff
            for staff in self._records.values()
            if (
                staff.department_id == department_id
                and staff.business_id == business_id
                and staff.client_id == client_id
            )
        ]

    # -----------------------------------------------
    # UPDATE
    # -----------------------------------------------

    def update(
        self,
        staff: StaffRecord,
        updated_staff: StaffRecord
    ) -> StaffRecord:

        if not isinstance(staff, StaffRecord):
            raise TypeError("staff must be a StaffRecord")

        if not isinstance(updated_staff, StaffRecord):
            raise TypeError("updated_staff must be a StaffRecord")

        existing = self.get_by_id(
            staff.staff_id,
            staff.business_id,
            staff.client_id
        )

        if existing is None:
            raise ValueError("Staff record does not exist")

        if (
            updated_staff.staff_id != existing.staff_id
            or updated_staff.business_id != existing.business_id
            or updated_staff.client_id != existing.client_id
            or updated_staff.created_at != existing.created_at
        ):
            raise ValueError(
                "Staff identity, tenant ownership, and created_at "
                "cannot be modified"
            )


        # if (
        #     updated_staff.user_id is not None
        #     and updated_staff.is_active
        #     and self._has_active_staff_for_user(
        #         user_id=updated_staff.user_id,
        #         business_id=updated_staff.business_id,
        #         client_id=updated_staff.client_id,
        #         exclude_staff_id=existing.staff_id
        #     )
        # ):
        #     raise ValueError(
        #         "User already has an active Staff record in this tenant"
        #     )

        self._records[existing.staff_id] = updated_staff

        return updated_staff
