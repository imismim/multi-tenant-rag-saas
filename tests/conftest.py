from collections.abc import AsyncIterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import Settings


@pytest.fixture(scope="session")
def docker_settings() -> Settings:
    """Settings from the environment / `.env`, for tests marked `db` only.

    Unit tests build their own `Settings(...)` and never need this.
    """
    return Settings()


@pytest.fixture(scope="session")
def test_database_url(docker_settings: Settings) -> str:
    """The dedicated test database, migrated to head once per test session."""
    url = docker_settings.test_database_url
    if url is None:
        pytest.fail("TEST_DATABASE_URL must be set to run tests marked `db`.")
    config = Config("alembic.ini")
    config.attributes["database_url"] = url
    config.attributes["configure_logging"] = False
    command.upgrade(config, "head")
    return url


@pytest.fixture
async def db_connection(test_database_url: str) -> AsyncIterator[AsyncConnection]:
    """A connection inside an outer transaction that is rolled back after the test."""
    # A fresh engine per test: each test runs in its own event loop.
    engine = create_async_engine(test_database_url, poolclass=NullPool)
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            yield connection
        finally:
            await transaction.rollback()
    await engine.dispose()


@pytest.fixture
def session_factory(db_connection: AsyncConnection) -> async_sessionmaker[AsyncSession]:
    """Sessions whose commits only release a savepoint inside the test's transaction."""
    return async_sessionmaker(
        bind=db_connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
    )


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session
