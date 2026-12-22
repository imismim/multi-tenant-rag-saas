"""Indexing a document: parse its stored file, chunk the text, embed the chunks, store them.

Runs in the worker (see `app/workers/tasks.py`), which owns retries and time limits.
"""

import time
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from app.core.logging import get_logger
from app.domain.chunking import chunk_pages
from app.domain.entities import Document, NewChunk
from app.domain.errors import NotFoundError, PermanentFailureError
from app.domain.parsing import extract_pages
from app.domain.ports import Embedder, FileStorage
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.services.documents import storage_key

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class IndexingRepositories:
    """The repositories of one transaction."""

    documents: DocumentRepository
    chunks: ChunkRepository


# Opens a transaction: committed when the block exits normally, rolled back otherwise.
# Errors meaning the database is unreachable come out as `TemporaryFailureError`.
TransactionFactory = Callable[[], AbstractAsyncContextManager[IndexingRepositories]]


class IndexingService:
    """Moves a document `pending -> processing -> ready`, or to `failed` with a message.

    Each database step is a short transaction of its own; none is open while the file is
    parsed or the embedding service is called.

    - `PermanentFailureError` (unreadable file, too many chunks, rejected request): the
      document is marked `failed` and `index` returns normally.
    - Anything else, such as `TemporaryFailureError`, propagates; the document stays
      `processing` with its earlier chunks, and the caller retries or calls `mark_failed`.
    """

    def __init__(
        self,
        *,
        transaction: TransactionFactory,
        storage: FileStorage,
        embedder: Embedder,
        chunk_size: int,
        chunk_overlap: int,
        max_chunks: int,
    ) -> None:
        self._transaction = transaction
        self._storage = storage
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_chunks = max_chunks

    async def index(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, *, attempt: int = 1
    ) -> None:
        """Index the document; re-running it replaces its chunks, never duplicates them.

        Ids that name no document of that workspace (deleted, or mixed up) are ignored.
        """
        started = time.monotonic()
        context = {
            "workspace_id": str(workspace_id),
            "document_id": str(document_id),
            "attempt": attempt,
        }

        async with self._transaction() as repositories:
            document = await repositories.documents.claim(workspace_id, document_id)
        if document is None:
            logger.info("document to index not found", extra={**context, "status": "missing"})
            return
        logger.info("indexing claimed", extra={**context, "status": document.status.value})

        try:
            chunks = await self._prepare(document)
        except PermanentFailureError as exc:
            await self._fail(workspace_id, document_id, exc, context, started)
            return

        async with self._transaction() as repositories:
            if await repositories.documents.get_for_update(workspace_id, document_id) is None:
                logger.info(
                    "indexed document was deleted meanwhile",
                    extra={**context, "status": "discarded"},
                )
                return
            await repositories.chunks.replace(workspace_id, document_id, chunks)
            await repositories.documents.mark_ready(
                workspace_id, document_id, chunk_count=len(chunks)
            )
        logger.info(
            "indexing ready",
            extra={
                **context,
                "status": "ready",
                "chunk_count": len(chunks),
                "duration_ms": _elapsed_ms(started),
            },
        )

    async def mark_failed(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, message: str
    ) -> None:
        """Mark the document `failed` with `message` and delete its chunks, in one transaction.

        Nothing happens if the document no longer exists. `message` is shown to users:
        it must not contain document text, filenames or secrets.
        """
        async with self._transaction() as repositories:
            if await repositories.documents.get_for_update(workspace_id, document_id) is None:
                return
            await repositories.chunks.delete_for_document(workspace_id, document_id)
            await repositories.documents.mark_failed(
                workspace_id, document_id, error_message=message
            )

    async def _prepare(self, document: Document) -> list[NewChunk]:
        """Read, parse, chunk and embed the document's file. No transaction is open here."""
        content = await self._read(document)
        pages = extract_pages(content, document.content_type)
        text_chunks = chunk_pages(
            pages,
            size=self._chunk_size,
            overlap=self._chunk_overlap,
            max_chunks=self._max_chunks,
        )
        vectors = await self._embedder.embed_documents([chunk.text for chunk in text_chunks])
        return [
            NewChunk(ordinal=chunk.ordinal, page=chunk.page, text=chunk.text, embedding=vector)
            for chunk, vector in zip(text_chunks, vectors, strict=True)
        ]

    async def _read(self, document: Document) -> bytes:
        key = storage_key(document.workspace_id, document.id)
        try:
            return b"".join([chunk async for chunk in self._storage.open(key)])
        except NotFoundError:
            raise PermanentFailureError("The stored file is missing.") from None

    async def _fail(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        error: PermanentFailureError,
        context: dict[str, object],
        started: float,
    ) -> None:
        await self.mark_failed(workspace_id, document_id, error.message)
        logger.warning(
            "indexing failed",
            extra={
                **context,
                "status": "failed",
                "error_code": error.code,
                "error_message": error.message,
                "duration_ms": _elapsed_ms(started),
            },
        )


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
