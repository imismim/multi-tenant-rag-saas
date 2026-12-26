"""Worker wiring that needs no running services."""

import uuid
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import Settings
from app.core.worker import WorkerConfigError, check_worker_settings, indexing_transaction
from app.domain.errors import TemporaryFailureError

BASE: dict[str, Any] = {
    "database_url": "postgresql+asyncpg://unused@localhost/unused",
    "redis_url": "redis://localhost:6379/0",
    "jwt_secret": "x" * 32,
    "celery_broker_url": "memory://",
    "voyage_api_key": "pa-key",
}


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{**BASE, **overrides})


def test_valid_worker_settings_pass() -> None:
    check_worker_settings(make_settings())


@pytest.mark.parametrize("key", [None, "", "   "])
def test_a_missing_voyage_api_key_is_rejected(key: str | None) -> None:
    with pytest.raises(WorkerConfigError, match="VOYAGE_API_KEY must be set"):
        check_worker_settings(make_settings(voyage_api_key=key))


def test_an_embedding_dimension_other_than_the_columns_is_rejected() -> None:
    with pytest.raises(WorkerConfigError, match=r"EMBEDDING_DIMENSION is 512.*1024"):
        check_worker_settings(make_settings(embedding_dimension=512))


async def test_an_unreachable_database_is_a_temporary_failure() -> None:
    # Port 1 on localhost: refused at once, no network involved.
    engine = create_async_engine(
        "postgresql+asyncpg://user:pass@127.0.0.1:1/db", poolclass=NullPool
    )
    try:
        with pytest.raises(TemporaryFailureError, match=r"The database is unavailable\."):
            async with indexing_transaction(async_sessionmaker(engine)) as repositories:
                await repositories.documents.claim(uuid.uuid4(), uuid.uuid4())
    finally:
        await engine.dispose()


async def test_other_errors_inside_the_transaction_are_not_translated() -> None:
    engine = create_async_engine("postgresql+asyncpg://user:pass@127.0.0.1:1/db")
    try:
        with pytest.raises(KeyError):
            async with indexing_transaction(async_sessionmaker(engine)):
                raise KeyError("bug")
    finally:
        await engine.dispose()
