"""In-memory fakes for the ports in `app/domain/ports.py`. No network, no Docker."""

import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

from app.domain.entities import (
    Chunk,
    ChunkHit,
    Document,
    DocumentPage,
    DocumentStatus,
    NewChunk,
    RefreshTokenRecord,
)
from app.domain.errors import ConflictError, NotFoundError
from app.domain.llm import Completed, LLMEvent, TextDelta
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.services.indexing import IndexingRepositories


class FakeRefreshTokenStore:
    """Same observable behavior as the Redis adapter, minus expiry."""

    def __init__(self) -> None:
        self.active: dict[str, RefreshTokenRecord] = {}
        self.used: dict[str, uuid.UUID] = {}
        self.families: dict[uuid.UUID, set[str]] = {}

    async def add(self, token_hash: str, record: RefreshTokenRecord) -> None:
        self.active[token_hash] = record
        self.families.setdefault(record.family_id, set()).add(token_hash)

    async def get(self, token_hash: str) -> RefreshTokenRecord | None:
        return self.active.get(token_hash)

    async def consume(self, token_hash: str) -> RefreshTokenRecord | None:
        record = self.active.pop(token_hash, None)
        if record is not None:
            self.used[token_hash] = record.family_id
        return record

    async def get_used_family(self, token_hash: str) -> uuid.UUID | None:
        return self.used.get(token_hash)

    async def revoke_family(self, family_id: uuid.UUID) -> None:
        for token_hash in self.families.pop(family_id, set()):
            self.active.pop(token_hash, None)


class FakeFileStorage:
    """Files in a dict.

    Unlike the local adapter, `save` is not atomic: bytes appear under the key as they
    arrive, so tests prove that services remove what was stored on failure themselves.
    """

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def save(self, key: str, chunks: AsyncIterator[bytes]) -> None:
        self.files[key] = b""
        async for chunk in chunks:
            self.files[key] += chunk

    async def open(self, key: str) -> AsyncIterator[bytes]:
        if key not in self.files:
            raise NotFoundError("File not found.")
        yield self.files[key]

    async def delete(self, key: str) -> None:
        self.files.pop(key, None)


class FakeDocumentRepository:
    """In-memory stand-in for `DocumentRepository`, for service unit tests.

    Not a port: it mirrors the real repository's observable behavior, which the
    DB-backed repository and API tests check against Postgres.
    """

    def __init__(self) -> None:
        self.documents: dict[uuid.UUID, Document] = {}
        # Every status a document was given after its upload, in order.
        self.status_history: dict[uuid.UUID, list[DocumentStatus]] = {}

    async def add(
        self,
        workspace_id: uuid.UUID,
        *,
        document_id: uuid.UUID,
        filename: str,
        content_type: str,
        size_bytes: int,
        sha256: str,
        uploaded_by: uuid.UUID | None,
    ) -> Document:
        for existing in self.documents.values():
            if (existing.workspace_id, existing.sha256) == (workspace_id, sha256):
                raise ConflictError(
                    f"Already uploaded as document {existing.id}.", code="duplicate_document"
                )
        now = datetime.now(UTC)
        document = Document(
            id=document_id,
            workspace_id=workspace_id,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=sha256,
            status=DocumentStatus.PENDING,
            error_message=None,
            uploaded_by=uploaded_by,
            created_at=now,
            updated_at=now,
            chunk_count=None,
            indexed_at=None,
        )
        self.documents[document_id] = document
        return document

    async def get(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document | None:
        document = self.documents.get(document_id)
        return document if document is not None and document.workspace_id == workspace_id else None

    async def list_documents(
        self,
        workspace_id: uuid.UUID,
        *,
        status: DocumentStatus | None,
        limit: int,
        offset: int,
    ) -> DocumentPage:
        matches = [
            d
            for d in self.documents.values()
            if d.workspace_id == workspace_id and status in (None, d.status)
        ]
        matches.sort(key=lambda d: (d.created_at, d.id), reverse=True)
        return DocumentPage(items=matches[offset : offset + limit], total=len(matches))

    async def delete(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> bool:
        if await self.get(workspace_id, document_id) is None:
            return False
        del self.documents[document_id]
        return True

    async def claim(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document | None:
        return self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.PROCESSING,
            chunk_count=None,
            indexed_at=None,
        )

    async def get_for_update(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        return await self.get(workspace_id, document_id)

    async def mark_ready(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, *, chunk_count: int
    ) -> None:
        self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.READY,
            error_message=None,
            chunk_count=chunk_count,
            indexed_at=datetime.now(UTC),
        )

    async def mark_failed(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, *, error_message: str
    ) -> None:
        self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.FAILED,
            error_message=error_message,
            chunk_count=None,
            indexed_at=None,
        )

    async def mark_pending(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        document = await self.get(workspace_id, document_id)
        if document is None or document.status is DocumentStatus.PROCESSING:
            return None
        return self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.PENDING,
            error_message=None,
            chunk_count=None,
            indexed_at=None,
        )

    def _update(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, **values: object
    ) -> Document | None:
        document = self.documents.get(document_id)
        if document is None or document.workspace_id != workspace_id:
            return None
        updated = replace(document, **values, updated_at=datetime.now(UTC))  # type: ignore[arg-type]
        self.documents[document_id] = updated
        self.status_history.setdefault(document_id, []).append(updated.status)
        return updated


class FakeChunkRepository:
    """In-memory stand-in for `ChunkRepository`; like the fake above, not a port."""

    def __init__(self) -> None:
        self.chunks: dict[tuple[uuid.UUID, uuid.UUID], list[NewChunk]] = {}
        # Retrieval: each workspace's ranked hits per retriever, set by tests.
        self.vector_hits: dict[uuid.UUID, list[ChunkHit]] = {}
        self.text_hits: dict[uuid.UUID, list[ChunkHit]] = {}
        self.searches: list[tuple[str, uuid.UUID, object, int]] = []  # (kind, ws, input, limit)
        self.ef_searches: list[int] = []

    async def vector_search(
        self, workspace_id: uuid.UUID, embedding: Sequence[float], *, limit: int, ef_search: int
    ) -> list[ChunkHit]:
        self.searches.append(("vector", workspace_id, list(embedding), limit))
        self.ef_searches.append(ef_search)
        return self.vector_hits.get(workspace_id, [])[:limit]

    async def text_search(
        self, workspace_id: uuid.UUID, query: str, *, limit: int
    ) -> list[ChunkHit]:
        self.searches.append(("text", workspace_id, query, limit))
        return self.text_hits.get(workspace_id, [])[:limit]

    async def replace(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, chunks: Sequence[NewChunk]
    ) -> None:
        self.chunks[(workspace_id, document_id)] = sorted(chunks, key=lambda c: c.ordinal)

    async def delete_for_document(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> int:
        return len(self.chunks.pop((workspace_id, document_id), []))

    async def list_for_document(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> list[Chunk]:
        return [
            Chunk(
                id=uuid.uuid5(document_id, str(chunk.ordinal)),
                workspace_id=workspace_id,
                document_id=document_id,
                ordinal=chunk.ordinal,
                page=chunk.page,
                text=chunk.text,
                created_at=datetime.now(UTC),
            )
            for chunk in self.chunks.get((workspace_id, document_id), [])
        ]


class FakeEmbedder:
    """Vectors of a fixed dimension; each vector's values are the text's length.

    `fail_with` makes every call raise; `on_call` runs before each call returns, so tests
    can change the world while "the embedding service" is busy.
    """

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self.queries: list[str] = []
        self.query_vector: list[float] | None = None  # returned by embed_query if set
        self.fail_with: Exception | None = None
        self.on_call: Callable[[], None] | None = None

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.on_call is not None:
            self.on_call()
        if self.fail_with is not None:
            raise self.fail_with
        return [[float(len(text))] * self.dimension for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.fail_with is not None:
            raise self.fail_with
        return self.query_vector or [1.0] * self.dimension


class FakeTransactions:
    """A transaction factory for `IndexingService` over the in-memory repositories.

    Records whether a transaction is open and how many were opened; no rollback.
    """

    def __init__(self, documents: FakeDocumentRepository, chunks: FakeChunkRepository) -> None:
        # The fakes mirror the repositories' interfaces (see above).
        self.repositories = IndexingRepositories(
            documents=cast(DocumentRepository, documents), chunks=cast(ChunkRepository, chunks)
        )
        self.open = False
        self.count = 0

    @asynccontextmanager
    async def __call__(self) -> AsyncIterator[IndexingRepositories]:
        assert not self.open, "transactions must not nest"
        self.open, self.count = True, self.count + 1
        try:
            yield self.repositories
        finally:
            self.open = False


class FakeIndexingQueue:
    """Records enqueued documents; `fail_with` makes `enqueue` raise (a broker outage)."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[uuid.UUID, uuid.UUID]] = []
        self.fail_with: Exception | None = None

    async def enqueue(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.enqueued.append((workspace_id, document_id))


class FakeReranker:
    """Scores each text from `scores` (default 0.0); `fail_with` makes every call raise."""

    def __init__(self) -> None:
        self.scores: dict[str, float] = {}
        self.calls: list[tuple[str, list[str]]] = []
        self.fail_with: Exception | None = None

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        if self.fail_with is not None:
            raise self.fail_with
        return [self.scores.get(text, 0.0) for text in texts]


class FakeLLMClient:
    """Streams `deltas`, then completes. `fail_with` raises after `fail_after` deltas."""

    def __init__(self) -> None:
        self.deltas: list[str] = ["Answer [1]."]
        self.truncated = False
        self.calls: list[tuple[str, str]] = []  # (system, prompt)
        self.fail_with: Exception | None = None
        self.fail_after = 0
        self.closed = 0  # streams that ended or were closed

    async def stream(self, *, system: str, prompt: str) -> AsyncGenerator[LLMEvent]:
        self.calls.append((system, prompt))
        try:
            for position, delta in enumerate(self.deltas):
                if self.fail_with is not None and position == self.fail_after:
                    raise self.fail_with
                yield TextDelta(delta)
            if self.fail_with is not None:
                raise self.fail_with
            yield Completed(truncated=self.truncated, input_tokens=100, output_tokens=10)
        finally:
            self.closed += 1
