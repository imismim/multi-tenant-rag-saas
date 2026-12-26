"""Wiring for the indexing worker: its resources and the per-task `IndexingService`.

Concrete adapters for the worker are chosen here and nowhere else.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache, partial

import httpx
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.local_file_storage import LocalFileStorage
from app.adapters.voyage_embedder import VoyageEmbedder
from app.core.config import Settings, get_settings
from app.db.models import EMBEDDING_DIMENSION
from app.db.session import create_engine, create_session_factory
from app.domain.errors import TemporaryFailureError
from app.domain.ports import FileStorage
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.services.indexing import IndexingRepositories, IndexingService


class WorkerConfigError(Exception):
    """The settings cannot run the indexing worker."""


def check_worker_settings(settings: Settings) -> None:
    if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value().strip():
        raise WorkerConfigError("VOYAGE_API_KEY must be set to run the indexing worker.")
    if settings.embedding_dimension != EMBEDDING_DIMENSION:
        raise WorkerConfigError(
            f"EMBEDDING_DIMENSION is {settings.embedding_dimension}, but the chunks table "
            f"stores vectors of {EMBEDDING_DIMENSION}; changing it needs a migration."
        )


@dataclass(frozen=True)
class WorkerResources:
    """Created once per worker process, on its first task.

    The engine keeps no pool: each task runs in its own event loop (`asyncio.run`).
    """

    settings: Settings
    voyage_api_key: str
    session_factory: async_sessionmaker[AsyncSession]
    file_storage: FileStorage


def build_worker_resources(settings: Settings) -> WorkerResources:
    check_worker_settings(settings)
    assert settings.voyage_api_key is not None  # checked above
    return WorkerResources(
        settings=settings,
        voyage_api_key=settings.voyage_api_key.get_secret_value(),
        session_factory=create_session_factory(create_engine(settings.database_url, pooled=False)),
        file_storage=LocalFileStorage(settings.storage_root),
    )


@lru_cache(maxsize=1)
def get_worker_resources() -> WorkerResources:
    return build_worker_resources(get_settings())


def _database_unavailable(exc: BaseException) -> bool:
    """Connection-level failures: refused, dropped, timed out, or too many connections."""
    if isinstance(exc, DBAPIError):
        return exc.connection_invalidated or isinstance(exc, OperationalError | InterfaceError)
    # asyncpg raises these unwrapped while connecting (refused, unreachable host, timeout).
    return isinstance(exc, OSError)


@asynccontextmanager
async def indexing_transaction(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[IndexingRepositories]:
    """One transaction for `IndexingService`: committed if the block succeeds.

    A database that cannot be reached becomes `TemporaryFailureError`, so the task retries.
    """
    try:
        async with session_factory() as session, session.begin():
            yield IndexingRepositories(
                documents=DocumentRepository(session), chunks=ChunkRepository(session)
            )
    except Exception as exc:
        if _database_unavailable(exc):
            raise TemporaryFailureError("The database is unavailable.") from exc
        raise


@asynccontextmanager
async def indexing_service_scope(resources: WorkerResources) -> AsyncIterator[IndexingService]:
    """An `IndexingService` for one task run.

    The HTTP client lives only as long as the run: its connections belong to the run's
    event loop.
    """
    settings = resources.settings
    async with httpx.AsyncClient() as client:
        yield IndexingService(
            transaction=partial(indexing_transaction, resources.session_factory),
            storage=resources.file_storage,
            embedder=VoyageEmbedder(
                client,
                api_key=resources.voyage_api_key,
                base_url=settings.voyage_base_url,
                model=settings.embedding_model,
                dimension=settings.embedding_dimension,
                batch_size=settings.embedding_batch_size,
                timeout_seconds=settings.embedding_timeout_seconds,
            ),
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
            max_chunks=settings.max_chunks_per_document,
        )
