"""In-memory fakes for the ports in `app/domain/ports.py`. No network, no Docker."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from app.domain.entities import Document, DocumentPage, DocumentStatus, RefreshTokenRecord
from app.domain.errors import ConflictError, NotFoundError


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
