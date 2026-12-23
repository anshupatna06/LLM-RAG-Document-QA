
from datetime import datetime, timezone

from agent.user_repository import InMemoryUserRepository
from agent.tenant_membership import (
    TenantMembership,
    TenantMembershipRole,
)
from agent.tenant_membership_repository import (
    InMemoryTenantMembershipRepository,
)
from agent.user_service import UserService

class TenantMembershipService:

    def __init__(
        self,
        membership_repository: InMemoryTenantMembershipRepository,
        user_service: UserService,
    ):
        if not isinstance(
            membership_repository,
            InMemoryTenantMembershipRepository,
        ):
            raise TypeError(
                "membership_repository must be an "
                "InMemoryTenantMembershipRepository."
            )

        

        if not isinstance(user_service, UserService):
            raise TypeError(
                "user_service must be a UserService."
            )

        self.membership_repository = membership_repository
        self.user_service = user_service

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _get_existing_user(self, user_id: str):
        user = self.user_service.get_user_by_id(user_id)

        if user is None:
            raise ValueError("User does not exist.")

        if not user.is_active:
            raise ValueError("Cannot create memebership for an inactive user")

        return user

    def _get_existing_membership(
        self,
        membership_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership:

        membership = self.membership_repository.get_by_id(
            membership_id=membership_id,
            business_id=business_id,
            client_id=client_id,
        )

        if membership is None:
            raise ValueError("Membership does not exist.")

        return membership

    # --------------------------------------------------
    # Create
    # --------------------------------------------------

    def create_membership(
        self,
        *,
        membership_id: str,
        user_id: str,
        business_id: str,
        client_id: str,
        role: TenantMembershipRole,
    ) -> TenantMembership:

        self._get_existing_user(user_id)

        membership = TenantMembership(
            membership_id=membership_id,
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
            role=role,
        )

        return self.membership_repository.add(membership)

    # --------------------------------------------------
    # Retrieve
    # --------------------------------------------------

    def get_membership(
        self,
        membership_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership | None:

        return self.membership_repository.get_by_id(
            membership_id=membership_id,
            business_id=business_id,
            client_id=client_id,
        )

    def get_active_membership(
        self,
        user_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership | None:

        return self.membership_repository.get_active_by_user_and_tenant(
            user_id=user_id,
            business_id=business_id,
            client_id=client_id,
        )

    # --------------------------------------------------
    # List
    # --------------------------------------------------

    def list_tenant_memberships(
        self,
        business_id: str,
        client_id: str,
    ) -> list[TenantMembership]:

        return self.membership_repository.list_by_tenant(
            business_id=business_id,
            client_id=client_id,
        )

    def list_user_memberships(
        self,
        user_id: str,
    ) -> list[TenantMembership]:

        self._get_existing_user(user_id)

        return self.membership_repository.list_by_user(user_id)




    def list_active_user_memberships(
        self,
        user_id: str,
    ) -> list[TenantMembership]:

        # Ensure the User exists and is active.
        self._get_existing_user(user_id)

        # Retrieve all memberships and retain only active ones.
        memberships = self.membership_repository.list_by_user(user_id)

        return [
            membership
            for membership in memberships
            if membership.is_active
        ]

    # --------------------------------------------------
    # Change role
    # --------------------------------------------------

    def change_role(
        self,
        membership_id: str,
        business_id: str,
        client_id: str,
        new_role: TenantMembershipRole,
    ) -> TenantMembership:

        existing = self._get_existing_membership(
            membership_id,
            business_id,
            client_id,
        )

        if not existing.is_active:
            raise ValueError(
                "Cannot change the role of a revoked membership."
            )

        if existing.role == new_role:
            return existing

        updated_data = existing.model_dump()

        updated_data["role"] = new_role
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_membership = TenantMembership(**updated_data)

        return self.membership_repository.update(
            existing,
            updated_membership,
        )

    # --------------------------------------------------
    # Revoke
    # --------------------------------------------------

    def revoke_membership(
        self,
        membership_id: str,
        business_id: str,
        client_id: str,
    ) -> TenantMembership:

        existing = self._get_existing_membership(
            membership_id,
            business_id,
            client_id,
        )

        # Revocation is idempotent.
        if not existing.is_active:
            return existing

        updated_data = existing.model_dump()

        updated_data["is_active"] = False
        updated_data["updated_at"] = datetime.now(timezone.utc)

        revoked_membership = TenantMembership(**updated_data)

        return self.membership_repository.update(
            existing,
            revoked_membership,
        )
