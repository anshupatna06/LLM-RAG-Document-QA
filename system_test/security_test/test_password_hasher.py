
import pytest

from argon2 import PasswordHasher as Argon2PasswordHasher
from argon2 import Type

from agent.security.password_hasher import (
    PasswordHasher,
    PasswordHashError,
)


@pytest.fixture
def hasher():
    return PasswordHasher()


def test_hash_password_returns_argon2id_hash(hasher):
    password_hash = hasher.hash_password("secure-password")

    assert password_hash.startswith("$argon2id$")
    assert password_hash != "secure-password"


def test_correct_password_verification(hasher):
    password = "secure-password"
    password_hash = hasher.hash_password(password)

    assert hasher.verify_password(password, password_hash) is True


def test_incorrect_password_verification(hasher):
    password_hash = hasher.hash_password("secure-password")

    assert hasher.verify_password(
        "wrong-password",
        password_hash
    ) is False


def test_same_password_generates_different_hashes(hasher):
    password = "secure-password"

    hash_one = hasher.hash_password(password)
    hash_two = hasher.hash_password(password)

    assert hash_one != hash_two

    assert hasher.verify_password(password, hash_one)
    assert hasher.verify_password(password, hash_two)


def test_empty_password_rejected(hasher):
    with pytest.raises(ValueError):
        hasher.hash_password("")


def test_non_string_password_rejected(hasher):
    with pytest.raises(TypeError):
        hasher.hash_password(None)


def test_empty_password_hash_rejected(hasher):
    with pytest.raises(ValueError):
        hasher.verify_password("password", "")


def test_malformed_hash_raises_custom_error(hasher):
    with pytest.raises(PasswordHashError):
        hasher.verify_password(
            "password",
            "not-a-valid-hash"
        )


def test_current_hash_does_not_need_rehash(hasher):
    password_hash = hasher.hash_password("secure-password")

    assert hasher.needs_rehash(password_hash) is False


def test_outdated_hash_needs_rehash(hasher):
    old_hasher = Argon2PasswordHasher(
        time_cost=1,
        memory_cost=19456,
        parallelism=1,
        hash_len=32,
        salt_len=16,
        type=Type.ID,
    )

    old_hash = old_hasher.hash("secure-password")

    assert hasher.needs_rehash(old_hash) is True


def test_malformed_hash_rejected_by_needs_rehash(hasher):
    with pytest.raises(PasswordHashError):
        hasher.needs_rehash("not-a-valid-hash")
