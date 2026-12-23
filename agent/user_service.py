
from datetime import datetime, timezone
from typing import Any

from agent.user import UserRecord
from agent.user_repository import InMemoryUserRepository


_UNSET = object()


class UserService:
    """
    Application service for User account operations.

    Responsibilities:
    - Coordinate User creation and updates.
    - Validate business-level User constraints.
    - Manage User account lifecycle.
    - Delegate persistence to the repository.

    Authentication and authorization are handled separately.
    """

    def __init__(
        self,
        repository: InMemoryUserRepository,
    ):
        self.repository = repository

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _get_existing_user(self, user_id: str) -> UserRecord:
        user = self.repository.get_by_id(user_id)

        if user is None:
            raise ValueError(
                f"User with ID '{user_id}' does not exist."
            )

        return user

    def _validate_email_uniqueness(
        self,
        email: str,
        exclude_user_id: str | None = None,
    ) -> None:
        if self.repository.exists_by_email(
            email,
            exclude_user_id=exclude_user_id,
        ):
            raise ValueError(
                f"User with email '{email}' already exists."
            )

    # --------------------------------------------------
    # Create User
    # --------------------------------------------------

    def create_user(self, **data: Any) -> UserRecord:
        user = UserRecord(**data)

        self._validate_email_uniqueness(user.email)

        return self.repository.add(user)

    # --------------------------------------------------
    # Retrieve User
    # --------------------------------------------------

    def get_user_by_id(
        self,
        user_id: str,
    ) -> UserRecord | None:
        return self.repository.get_by_id(user_id)

    def get_user_by_email(
        self,
        email: str,
    ) -> UserRecord | None:
        return self.repository.get_by_email(email)

    # --------------------------------------------------
    # Update User
    # --------------------------------------------------

    def update_user(
        self,
        user_id: str,
        *,
        email: Any = _UNSET,
    ) -> UserRecord:
        existing_user = self._get_existing_user(user_id)

        changes = {}

        if email is not _UNSET:
            changes["email"] = email

        if not changes:
            raise ValueError(
                "No changes provided for User update."
            )

        updated_data = existing_user.model_dump()

        updated_data.update(changes)

        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_user = UserRecord(**updated_data)

        self._validate_email_uniqueness(
            updated_user.email,
            exclude_user_id=user_id,
        )

        return self.repository.update(
            existing_user,
            updated_user,
        )

    # --------------------------------------------------
    # Password Management
    # --------------------------------------------------

    def set_password_hash(
        self,
        user_id: str,
        password_hash: str,
    ) -> UserRecord:
        existing_user = self._get_existing_user(user_id)

        updated_data = existing_user.model_dump()

        updated_data["password_hash"] = password_hash
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_user = UserRecord(**updated_data)

        return self.repository.update(
            existing_user,
            updated_user,
        )

    # --------------------------------------------------
    # Email Verification
    # --------------------------------------------------

    def verify_email(
        self,
        user_id: str,
    ) -> UserRecord:
        existing_user = self._get_existing_user(user_id)

        if existing_user.email_verified:
            return existing_user

        updated_data = existing_user.model_dump()

        updated_data["email_verified"] = True
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_user = UserRecord(**updated_data)

        return self.repository.update(
            existing_user,
            updated_user,
        )

    # --------------------------------------------------
    # Account Lifecycle
    # --------------------------------------------------

    def deactivate_user(
        self,
        user_id: str,
    ) -> UserRecord:
        existing_user = self._get_existing_user(user_id)

        if not existing_user.is_active:
            return existing_user

        updated_data = existing_user.model_dump()

        updated_data["is_active"] = False
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_user = UserRecord(**updated_data)

        return self.repository.update(
            existing_user,
            updated_user,
        )

    def activate_user(
        self,
        user_id: str,
    ) -> UserRecord:
        existing_user = self._get_existing_user(user_id)

        if existing_user.is_active:
            return existing_user

        updated_data = existing_user.model_dump()

        updated_data["is_active"] = True
        updated_data["updated_at"] = datetime.now(timezone.utc)

        updated_user = UserRecord(**updated_data)

        return self.repository.update(
            existing_user,
            updated_user,
        )
