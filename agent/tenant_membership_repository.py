
from agent.tenant_membership import TenantMembership


class InMemoryTenantMembershipRepository:

    def __init__(self):
        self._records: dict[str, TenantMembership] = {}

    def _get_active_membership(
        self,
        user_id: str,
        business_id: str,
        client_id: str,
        exclude_membership_id: str | None = None,
    ) -> TenantMembership | None:

        for membership in self._records.values():
            if (
                membership.membership_id != exclude_membership_id
                and membership.user_id == user_id
                and membership.business_id == business_id
                and membership.client_id == client_id
                and membership.is_active
            ):
                return membership

        return None

    def add(
        self,
        membership: TenantMembership,
    ) -> TenantMembership:

        if not isinstance(membership, TenantMembership):
            raise TypeError("membership must be a TenantMembership.")

        if membership.membership_id in self._records:
            raise ValueError("Membership ID already exists.")

        if membership.is_active:
            existing = self._get_active_membership(
                user_id=membership.user_id,
                business_id=membership.business_id,
                client_id=membership.client_id,
            )

            if existing is not None:
                raise ValueError(
                    "User already has an active membership in this tenant."
                )

        self._records[membership.membership_id] = membership

        return membership

    def get_by_id(
        self,
        membership_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership | None:

        membership = self._records.get(membership_id)

        if membership is None:
            return None

        if (
            membership.business_id != business_id
            or membership.client_id != client_id
        ):
            return None

        return membership

    def get_active_by_user_and_tenant(
        self,
        user_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership | None:

        return self._get_active_membership(
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
        )

    def list_by_tenant(
        self,
        business_id: str,
        client_id: str,
    ) -> list[TenantMembership]:

        return [
            membership
            for membership in self._records.values()
            if (
                membership.business_id == business_id
                and membership.client_id == client_id
            )
        ]

    def list_by_user(
        self,
        user_id: str,
    ) -> list[TenantMembership]:

        return [
            membership
            for membership in self._records.values()
            if membership.user_id == user_id
        ]

    def exists_active_membership(
        self,
        user_id: str,
        business_id: str,
        client_id: str,
        exclude_membership_id: str | None = None,
    ) -> bool:

        return self._get_active_membership(
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
            exclude_membership_id=exclude_membership_id,
        ) is not None

    def update(
        self,
        membership: TenantMembership,
        updated_membership: TenantMembership,
    ) -> TenantMembership:

        if not isinstance(membership, TenantMembership):
            raise TypeError("membership must be a TenantMembership.")

        if not isinstance(updated_membership, TenantMembership):
            raise TypeError(
                "updated_membership must be a TenantMembership."
            )

        existing = self.get_by_id(
            membership_id=membership.membership_id,
            business_id=membership.business_id,
            client_id=membership.client_id,
        )

        if existing is None:
            raise ValueError("Membership does not exist.")

        if existing != membership:
            raise ValueError("Membership record is stale.")

        # Membership identity and tenant scope are immutable.
        immutable_fields = (
            "membership_id",
            "user_id",
            "business_id",
            "client_id",
            "created_at",
        )

        for field in immutable_fields:
            if getattr(existing, field) != getattr(updated_membership, field):
                raise ValueError(
                    f"{field} cannot be changed."
                )

        if updated_membership.updated_at < existing.updated_at:
            raise ValueError(
                "updated_at cannot be earlier than the existing updated_at."
            )

        # A revoked membership is a permanent historical record.
        if not existing.is_active:
            raise ValueError(
                "A revoked membership cannot be modified or reactivated."
            )

        # Only one active membership per User per tenant.
        if updated_membership.is_active:
            conflicting = self._get_active_membership(
                user_id=updated_membership.user_id,
                business_id=updated_membership.business_id,
                client_id=updated_membership.client_id,
                exclude_membership_id=existing.membership_id,
            )

            if conflicting is not None:
                raise ValueError(
                    "User already has another active membership in this tenant."
                )

        self._records[existing.membership_id] = updated_membership

        return updated_membership
