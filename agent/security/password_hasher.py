
from argon2 import PasswordHasher as Argon2PasswordHasher
from argon2 import Type
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)


class PasswordHashError(ValueError):
    """Raised when a stored password hash is invalid or unusable."""


class PasswordHasher:
    """
    Handles password hashing and verification using Argon2id.

    This component does not manage Users, password policies,
    authentication, or persistence.
    """

    # Argon2id configuration.
    # Centralized here so the cost can be tuned in one place.
    TIME_COST = 3
    MEMORY_COST = 65536  # 64 MiB, expressed in KiB
    PARALLELISM = 4

    HASH_LENGTH = 32
    SALT_LENGTH = 16

    def __init__(self) -> None:
        self._hasher = Argon2PasswordHasher(
            time_cost=self.TIME_COST,
            memory_cost=self.MEMORY_COST,
            parallelism=self.PARALLELISM,
            hash_len=self.HASH_LENGTH,
            salt_len=self.SALT_LENGTH,
            type=Type.ID,
        )

    def hash_password(self, password: str) -> str:
        """
        Hash a plaintext password and return its encoded hash.
        """

        if not isinstance(password, str):
            raise TypeError("Password must be a string.")

        if not password:
            raise ValueError("Password cannot be empty.")

        return self._hasher.hash(password)

    def verify_password(
        self,
        password: str,
        password_hash: str,
    ) -> bool:
        """
        Verify a plaintext password against a stored hash.

        Returns False for an incorrect password.
        Raises PasswordHashError for an invalid stored hash.
        """

        if not isinstance(password, str):
            raise TypeError("Password must be a string.")

        if not isinstance(password_hash, str):
            raise TypeError("Password hash must be a string.")

        if not password_hash:
            raise ValueError("Password hash cannot be empty.")

        try:
            return self._hasher.verify(password_hash, password)

        except VerifyMismatchError:
            return False

        except (InvalidHashError, VerificationError) as exc:
            raise PasswordHashError(
                "Stored password hash is invalid or cannot be verified."
            ) from exc

    def needs_rehash(self, password_hash: str) -> bool:
        """
        Check whether a stored hash uses outdated parameters.
        """

        if not isinstance(password_hash, str):
            raise TypeError("Password hash must be a string.")

        if not password_hash:
            raise ValueError("Password hash cannot be empty.")

        try:
            return self._hasher.check_needs_rehash(password_hash)

        except (InvalidHashError, VerificationError) as exc:
            raise PasswordHashError(
                "Stored password hash is invalid."
            ) from exc
