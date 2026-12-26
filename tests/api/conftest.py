"""App and client for API tests marked `db`: real sessions on the test DB, fake refresh store,
fake file storage, a fake indexing queue and a fake embedder and reranker (no network, even
when `.env` holds a real Voyage key)."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.dependencies import AppResources, get_refresh_token_store
from app.core.security import PasswordHasher
from app.db.models import EMBEDDING_DIMENSION
from app.domain.entities import WorkspaceRole
from app.main import create_app
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository
from tests.api.helpers import bearer
from tests.fakes import (
    FakeEmbedder,
    FakeFileStorage,
    FakeIndexingQueue,
    FakeLLMClient,
    FakeRefreshTokenStore,
    FakeReranker,
)


@pytest.fixture
def hasher() -> PasswordHasher:
    """Override in a test module to spy on hashing."""
    return PasswordHasher()


@pytest.fixture
def file_storage() -> FakeFileStorage:
    return FakeFileStorage()


@pytest.fixture
def indexing_queue() -> FakeIndexingQueue:
    return FakeIndexingQueue()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=EMBEDDING_DIMENSION)


@pytest.fixture
def reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def app(
    docker_settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    hasher: PasswordHasher,
    file_storage: FakeFileStorage,
    indexing_queue: FakeIndexingQueue,
    embedder: FakeEmbedder,
    reranker: FakeReranker,
    llm: FakeLLMClient,
) -> FastAPI:
    # Policies the tests assert on are pinned, so a local .env cannot change the results.
    app = create_app(docker_settings.model_copy(update={"password_min_length": 12}))
    resources: AppResources = app.state.resources
    app.state.resources = replace(
        resources,
        session_factory=session_factory,
        password_hasher=hasher,
        file_storage=file_storage,
        indexing_queue=indexing_queue,
        embedder=embedder,
        reranker=reranker,
        llm=llm,
    )
    store = FakeRefreshTokenStore()
    app.dependency_overrides[get_refresh_token_store] = lambda: store
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@dataclass(frozen=True)
class Caller:
    id: uuid.UUID
    email: str
    headers: dict[str, str]


MakeUser = Callable[[str], Awaitable[Caller]]
AddMember = Callable[[uuid.UUID, Caller, WorkspaceRole], Awaitable[None]]


@pytest.fixture
def make_user(app: FastAPI, session_factory: async_sessionmaker[AsyncSession]) -> MakeUser:
    """Insert a user directly (no Argon2 cost) and return them with a valid bearer header."""

    async def make(name: str) -> Caller:
        async with session_factory() as session:
            user = await UserRepository(session).add(
                email=f"{name.lower()}@example.com", name=name, password_hash="unused"
            )
            await session.commit()
        resources: AppResources = app.state.resources
        return Caller(user.id, user.email, bearer(resources.access_tokens.issue(user.id)))

    return make


@pytest.fixture
def add_member(session_factory: async_sessionmaker[AsyncSession]) -> AddMember:
    """Insert a membership directly, bypassing the role rules (test setup only)."""

    async def add(workspace_id: uuid.UUID, caller: Caller, role: WorkspaceRole) -> None:
        async with session_factory() as session:
            await MembershipRepository(session).add(workspace_id, caller.id, role)
            await session.commit()

    return add
