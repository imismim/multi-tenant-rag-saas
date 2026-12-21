"""App and client for API tests marked `db`: real sessions on the test DB, fake refresh store."""

from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.dependencies import AppResources, get_refresh_token_store
from app.core.security import PasswordHasher
from app.main import create_app
from tests.fakes import FakeRefreshTokenStore


@pytest.fixture
def hasher() -> PasswordHasher:
    """Override in a test module to spy on hashing."""
    return PasswordHasher()


@pytest.fixture
def app(
    docker_settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    hasher: PasswordHasher,
) -> FastAPI:
    app = create_app(docker_settings)
    resources: AppResources = app.state.resources
    app.state.resources = replace(
        resources, session_factory=session_factory, password_hasher=hasher
    )
    store = FakeRefreshTokenStore()
    app.dependency_overrides[get_refresh_token_store] = lambda: store
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
