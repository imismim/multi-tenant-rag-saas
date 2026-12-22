"""Wiring: builds the app's long-lived resources and the per-request objects.

Concrete adapters are chosen here and nowhere else.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.adapters.celery_indexing_queue import CeleryIndexingQueue
from app.adapters.local_file_storage import LocalFileStorage
from app.adapters.redis_refresh_token_store import RedisRefreshTokenStore
from app.core.config import Settings
from app.core.security import AccessTokenCodec, PasswordHasher
from app.db.session import create_engine, create_session_factory
from app.domain.ports import FileStorage, IndexingQueue, RefreshTokenStore
from app.repositories.documents import DocumentRepository
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository
from app.repositories.workspaces import WorkspaceRepository
from app.services.auth import AuthService
from app.services.documents import DocumentService
from app.services.memberships import MembershipService
from app.services.refresh_tokens import RefreshTokenService
from app.services.transaction import TransactionHooks
from app.services.workspaces import WorkspaceService

_HOOKS_KEY = "transaction_hooks"


@dataclass(frozen=True)
class AppResources:
    """Created once per app by `create_app`, closed by its lifespan."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    password_hasher: PasswordHasher
    access_tokens: AccessTokenCodec
    file_storage: FileStorage
    indexing_queue: IndexingQueue

    async def start(self) -> None:
        """Fail at startup, not on the first upload, if the storage root cannot be created."""
        await asyncio.to_thread(self.settings.storage_root.mkdir, parents=True, exist_ok=True)

    async def aclose(self) -> None:
        await self.redis.aclose()
        await self.engine.dispose()


def build_resources(settings: Settings) -> AppResources:
    engine = create_engine(settings.database_url)  # connects lazily
    return AppResources(
        settings=settings,
        engine=engine,
        session_factory=create_session_factory(engine),
        redis=Redis.from_url(settings.redis_url, decode_responses=True),  # connects lazily
        password_hasher=PasswordHasher(),
        access_tokens=AccessTokenCodec(
            secret=settings.jwt_secret.get_secret_value(),
            algorithm=settings.jwt_algorithm,
            ttl=timedelta(minutes=settings.access_token_ttl_minutes),
        ),
        file_storage=LocalFileStorage(settings.storage_root),
        indexing_queue=CeleryIndexingQueue(settings.celery_broker_url),  # connects lazily
    )


def get_resources(request: Request) -> AppResources:
    resources = request.app.state.resources
    assert isinstance(resources, AppResources)
    return resources


Resources = Annotated[AppResources, Depends(get_resources)]


async def get_session(resources: Resources) -> AsyncIterator[AsyncSession]:
    """One session (one transaction) per request, committed if the endpoint succeeds.

    Use with `Depends(get_session, scope="function")` so the commit happens before the
    response is sent; a failed commit then becomes an error response, not a lost write.
    Afterwards runs the session's `TransactionHooks` for the outcome.
    """
    async with resources.session_factory() as session:
        hooks = TransactionHooks()
        session.info[_HOOKS_KEY] = hooks
        try:
            yield session
            await session.commit()
        except BaseException:
            try:
                await session.rollback()
            finally:
                # Also when the rollback fails (e.g. the connection dropped mid-commit).
                await hooks.rolled_back()
            raise
        await hooks.committed()


Session = Annotated[AsyncSession, Depends(get_session, scope="function")]


def get_transaction_hooks(session: Session) -> TransactionHooks:
    """The hooks of the request's transaction (the one `get_session` opened)."""
    hooks = session.info[_HOOKS_KEY]
    assert isinstance(hooks, TransactionHooks)
    return hooks


def get_access_token_codec(resources: Resources) -> AccessTokenCodec:
    return resources.access_tokens


def get_refresh_token_store(resources: Resources) -> RefreshTokenStore:
    ttl = timedelta(days=resources.settings.refresh_token_ttl_days)
    return RedisRefreshTokenStore(resources.redis, ttl=ttl)


def get_auth_service(
    session: Session,
    resources: Resources,
    refresh_store: Annotated[RefreshTokenStore, Depends(get_refresh_token_store)],
) -> AuthService:
    return AuthService(
        users=UserRepository(session),
        password_hasher=resources.password_hasher,
        access_tokens=resources.access_tokens,
        refresh_tokens=RefreshTokenService(refresh_store),
        password_min_length=resources.settings.password_min_length,
    )


def get_workspace_service(session: Session) -> WorkspaceService:
    return WorkspaceService(
        workspaces=WorkspaceRepository(session), memberships=MembershipRepository(session)
    )


def get_membership_service(session: Session) -> MembershipService:
    return MembershipService(
        memberships=MembershipRepository(session), users=UserRepository(session)
    )


def get_document_service(
    session: Session,
    resources: Resources,
    hooks: Annotated[TransactionHooks, Depends(get_transaction_hooks)],
) -> DocumentService:
    return DocumentService(
        documents=DocumentRepository(session),
        storage=resources.file_storage,
        hooks=hooks,
        queue=resources.indexing_queue,
        max_upload_bytes=resources.settings.max_upload_bytes,
    )
