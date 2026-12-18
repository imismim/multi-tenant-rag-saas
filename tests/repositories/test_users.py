import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.errors import ConflictError
from app.repositories.users import UserRepository

pytestmark = pytest.mark.db


@pytest.fixture
def users(session: AsyncSession) -> UserRepository:
    return UserRepository(session)


async def test_add_returns_the_stored_user(users: UserRepository) -> None:
    user = await users.add(email="ada@example.com", name="Ada", password_hash="hash")

    assert isinstance(user.id, uuid.UUID)
    assert user.email == "ada@example.com"
    assert user.name == "Ada"
    assert user.password_hash == "hash"
    assert user.created_at.tzinfo is not None


async def test_get_by_id(users: UserRepository) -> None:
    created = await users.add(email="ada@example.com", name="Ada", password_hash="hash")

    assert await users.get(created.id) == created
    assert await users.get(uuid.uuid4()) is None


async def test_get_by_email_ignores_case(users: UserRepository) -> None:
    created = await users.add(email="ada@example.com", name="Ada", password_hash="hash")

    assert await users.get_by_email("ADA@Example.com") == created
    assert await users.get_by_email("nobody@example.com") is None


async def test_duplicate_email_is_a_conflict_regardless_of_case(users: UserRepository) -> None:
    await users.add(email="ada@example.com", name="Ada", password_hash="hash")

    with pytest.raises(ConflictError) as exc_info:
        await users.add(email="ADA@example.com", name="Other Ada", password_hash="hash")
    assert exc_info.value.code == "email_taken"


async def test_session_stays_usable_after_a_conflict(users: UserRepository) -> None:
    await users.add(email="ada@example.com", name="Ada", password_hash="hash")
    with pytest.raises(ConflictError):
        await users.add(email="ada@example.com", name="Ada", password_hash="hash")

    other = await users.add(email="grace@example.com", name="Grace", password_hash="hash")

    assert await users.get(other.id) == other
