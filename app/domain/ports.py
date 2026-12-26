"""Ports: Protocols that services depend on. Concrete adapters live in `app/adapters/`."""

import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from typing import Protocol

from app.domain.entities import RefreshTokenRecord
from app.domain.llm import LLMEvent


class RefreshTokenStore(Protocol):
    """Server-side state of refresh tokens. Keys are SHA-256 hashes, never raw tokens.

    Entries expire after the refresh token TTL, which the adapter owns.
    """

    async def add(self, token_hash: str, record: RefreshTokenRecord) -> None:
        """Store an active token and add it to its family."""
        ...

    async def get(self, token_hash: str) -> RefreshTokenRecord | None:
        """Return the active token's record without consuming it."""
        ...

    async def consume(self, token_hash: str) -> RefreshTokenRecord | None:
        """Atomically remove an active token and remember it as used.

        Returns None if the token is not active; of two concurrent calls for the same
        hash, at most one gets the record.
        """
        ...

    async def get_used_family(self, token_hash: str) -> uuid.UUID | None:
        """Return the family of a token that was already consumed, if remembered."""
        ...

    async def revoke_family(self, family_id: uuid.UUID) -> None:
        """Remove every active token of the family."""
        ...


class FileStorage(Protocol):
    """Stored files, addressed by opaque keys built by services from ids only.

    A key never contains user input such as an original filename.
    """

    async def save(self, key: str, chunks: AsyncIterator[bytes]) -> None:
        """Store the stream under `key`, replacing any file already there.

        If the stream raises, the error propagates and no new file appears under `key`.
        """
        ...

    def open(self, key: str) -> AsyncIterator[bytes]:
        """Stream the file's bytes. Iterating raises `NotFoundError` if `key` is missing."""
        ...

    async def delete(self, key: str) -> None:
        """Remove the file. A missing key is not an error."""
        ...


class Embedder(Protocol):
    """Turns document chunks into vectors for similarity search.

    Errors: `TemporaryFailureError` when the service is unavailable for now (worth a
    retry), `PermanentFailureError` when it rejects the request.
    """

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the order of `texts`."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """The vector of a search query, comparable with the documents' vectors."""
        ...


class IndexingQueue(Protocol):
    """Hands documents to the indexing worker. Messages carry ids only, never content."""

    async def enqueue(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> None:
        """Queue the document for indexing; raises if the queue cannot be reached."""
        ...


class Reranker(Protocol):
    """Scores how relevant each text is to a query, more precisely than first-stage retrieval.

    Errors: `TemporaryFailureError` when the service is unavailable for now,
    `PermanentFailureError` when it rejects the request.
    """

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, in the order of `texts`; higher is more relevant."""
        ...


class LLMClient(Protocol):
    """Writes text with a large language model.

    Errors, raised before or during the stream: `TemporaryFailureError` when the service is
    unavailable for now or the stream breaks off, `PermanentFailureError` when it rejects the
    request or the generation fails.
    """

    def stream(self, *, system: str, prompt: str) -> AsyncGenerator[LLMEvent]:
        """`TextDelta`s as they are written, then exactly one `Completed`.

        Close the generator (`contextlib.aclosing`) to abandon the request early.
        """
        ...
