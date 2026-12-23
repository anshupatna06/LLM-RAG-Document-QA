
from agent.user import UserRecord


class InMemoryUserRepository:
    """
    In-memory repository for UserRecord.

    Responsibilities:
    - Store User records.
    - Enforce unique User IDs.
    - Enforce globally unique normalized email addresses.
    - Provide User lookup and update operations.

    This repository does not handle authentication,
    password hashing, or authorization.
    """

    def __init__(self):
        self._records: dict[str, UserRecord] = {}

    @staticmethod
    def _normalize_email(email: str) -> str:
        if not isinstance(email, str):
            raise TypeError("Email must be a string.")

        return email.strip().lower()

    def add(self, user: UserRecord) -> UserRecord:
        if not isinstance(user, UserRecord):
            raise TypeError("Expected a UserRecord instance.")

        if user.user_id in self._records:
            raise ValueError(
                f"User with ID '{user.user_id}' already exists."
            )

        if self.exists_by_email(user.email):
            raise ValueError(
                f"User with email '{user.email}' already exists."
            )

        self._records[user.user_id] = user

        return user

    def get_by_id(self, user_id: str) -> UserRecord | None:
        return self._records.get(user_id)

    def get_by_email(self, email: str) -> UserRecord | None:
        normalized_email = self._normalize_email(email)

        for user in self._records.values():
            if user.email == normalized_email:
                return user

        return None

    def exists_by_email(
        self,
        email: str,
        exclude_user_id: str | None = None,
    ) -> bool:
        normalized_email = self._normalize_email(email)

        for user in self._records.values():
            if user.user_id == exclude_user_id:
                continue

            if user.email == normalized_email:
                return True

        return False

    def update(
        self,
        user: UserRecord,
        updated_user: UserRecord,
    ) -> UserRecord:
        if not isinstance(user, UserRecord):
            raise TypeError("Expected a UserRecord instance.")

        if not isinstance(updated_user, UserRecord):
            raise TypeError("Expected an updated UserRecord instance.")

        existing_user = self.get_by_id(user.user_id)

        if existing_user is None:
            raise ValueError(
                f"User with ID '{user.user_id}' does not exist."
            )

        if updated_user.user_id != user.user_id:
            raise ValueError("User ID cannot be changed.")

        if updated_user.created_at != existing_user.created_at:
            raise ValueError("created_at cannot be changed.")

        if self.exists_by_email(
            updated_user.email,
            exclude_user_id=user.user_id,
        ):
            raise ValueError(
                f"User with email '{updated_user.email}' "
                "already exists."
            )

        self._records[user.user_id] = updated_user

        return updated_user
