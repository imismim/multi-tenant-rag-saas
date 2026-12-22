"""Wiring: builds the app's long-lived resources and the per-request objects.

Concrete adapters are chosen here and nowhere else.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated

import httpx
from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.adapters.celery_indexing_queue import CeleryIndexingQueue
from app.adapters.gemini_llm_client import GeminiLLMClient
from app.adapters.local_file_storage import LocalFileStorage
from app.adapters.redis_refresh_token_store import RedisRefreshTokenStore
from app.adapters.voyage_embedder import VoyageEmbedder
from app.adapters.voyage_reranker import VoyageReranker
from app.core.config import Settings
from app.core.logging import get_logger
from app.core.security import AccessTokenCodec, PasswordHasher
from app.db.session import create_engine, create_session_factory
from app.domain.errors import ServiceUnavailableError
from app.domain.ports import (
    Embedder,
    FileStorage,
    IndexingQueue,
    LLMClient,
    RefreshTokenStore,
    Reranker,
)
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository
from app.repositories.workspaces import WorkspaceRepository
from app.services.answers import AnswerLimits, AnswerService
from app.services.auth import AuthService
from app.services.documents import DocumentService
from app.services.memberships import MembershipService
from app.services.refresh_tokens import RefreshTokenService
from app.services.search import SearchLimits, SearchService
from app.services.transaction import TransactionHooks
from app.services.workspaces import WorkspaceService

logger = get_logger(__name__)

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
    http_client: httpx.AsyncClient  # shared by the HTTP adapters; one event loop per process
    embedder: Embedder | None  # None without VOYAGE_API_KEY: search answers 503
    reranker: Reranker | None  # None when reranking is disabled (or there is no key)
    llm: LLMClient | None  # None without GEMINI_API_KEY: chat answers 503

    async def start(self) -> None:
        """Fail at startup, not on the first upload, if the storage root cannot be created."""
        await asyncio.to_thread(self.settings.storage_root.mkdir, parents=True, exist_ok=True)

    async def aclose(self) -> None:
        await self.http_client.aclose()
        await self.redis.aclose()
        await self.engine.dispose()


def build_resources(settings: Settings) -> AppResources:
    engine = create_engine(settings.database_url)  # connects lazily
    http_client = httpx.AsyncClient()  # connects lazily
    embedder, reranker = _search_adapters(settings, http_client)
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
        http_client=http_client,
        embedder=embedder,
        reranker=reranker,
        llm=_chat_model(settings, http_client),
    )


def _search_adapters(
    settings: Settings, client: httpx.AsyncClient
) -> tuple[Embedder | None, Reranker | None]:
    """Voyage AI for query embeddings and reranking; neither without an API key."""
    if settings.voyage_api_key is None:
        logger.warning("search disabled", extra={"reason": "VOYAGE_API_KEY is not set"})
        return None, None
    api_key = settings.voyage_api_key.get_secret_value()
    embedder = VoyageEmbedder(
        client,
        api_key=api_key,
        base_url=settings.voyage_base_url,
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
    )
    if not settings.rerank_enabled:
        return embedder, None
    reranker = VoyageReranker(
        client,
        api_key=api_key,
        base_url=settings.voyage_base_url,
        model=settings.rerank_model,
        timeout_seconds=settings.rerank_timeout_seconds,
    )
    return embedder, reranker


def _chat_model(settings: Settings, client: httpx.AsyncClient) -> LLMClient | None:
    """Google Gemini; None without an API key."""
    if settings.gemini_api_key is None:
        logger.warning("chat disabled", extra={"reason": "GEMINI_API_KEY is not set"})
        return None
    return GeminiLLMClient(
        client,
        api_key=settings.gemini_api_key.get_secret_value(),
        base_url=settings.gemini_base_url,
        model=settings.chat_model,
        thinking_level=settings.chat_thinking_level,
        max_output_tokens=settings.chat_max_output_tokens,
        timeout_seconds=settings.chat_timeout_seconds,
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


def get_search_service(session: Session, resources: Resources) -> SearchService:
    """Declare it after the membership check, so non-members get 404 rather than 503."""
    if resources.embedder is None:
        raise ServiceUnavailableError(
            "Search is temporarily unavailable.", code="search_unavailable"
        )
    settings = resources.settings
    return SearchService(
        chunks=ChunkRepository(session),
        embedder=resources.embedder,
        reranker=resources.reranker,
        limits=SearchLimits(
            candidates_per_retriever=settings.search_candidates_per_retriever,
            rrf_k=settings.search_rrf_k,
            default_top_k=settings.search_default_top_k,
            max_top_k=settings.search_max_top_k,
            max_query_chars=settings.search_max_query_chars,
            hnsw_ef_search=settings.search_hnsw_ef_search,
        ),
    )


def get_answer_service(
    resources: Resources, search: Annotated[SearchService, Depends(get_search_service)]
) -> AnswerService:
    """Declare it after the membership check, like `get_search_service`."""
    if resources.llm is None:
        raise ServiceUnavailableError("Chat is temporarily unavailable.", code="chat_unavailable")
    settings = resources.settings
    return AnswerService(
        search=search,
        llm=resources.llm,
        limits=AnswerLimits(
            context_chunks=settings.chat_context_chunks,
            max_context_chars=settings.chat_max_context_chars,
            min_rerank_score=settings.chat_min_rerank_score,
        ),
    )
