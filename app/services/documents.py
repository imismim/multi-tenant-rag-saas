import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial

from app.core.logging import get_logger
from app.domain.entities import Document, DocumentPage, DocumentStatus, Membership
from app.domain.errors import ConflictError, NotFoundError
from app.domain.ports import FileStorage, IndexingQueue
from app.domain.uploads import UploadInspector, check_filename
from app.repositories.documents import DocumentRepository
from app.services.transaction import TransactionHooks

logger = get_logger(__name__)


def storage_key(workspace_id: uuid.UUID, document_id: uuid.UUID) -> str:
    """Built from ids only: the original filename never reaches storage."""
    return f"{workspace_id}/{document_id}"


def _not_found() -> NotFoundError:
    return NotFoundError("Document not found.")


async def _inspected(
    chunks: AsyncIterator[bytes], inspector: UploadInspector
) -> AsyncIterator[bytes]:
    """Pass the chunks through, validating each, then the whole file before the stream ends.

    A violation raises inside the storage's `save`, before the file is complete.
    """
    async for chunk in chunks:
        inspector.feed(chunk)
        yield chunk
    inspector.finish()


async def _chain(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    yield first
    async for chunk in rest:
        yield chunk


@dataclass(frozen=True, slots=True)
class DocumentDownload:
    document: Document
    chunks: AsyncIterator[bytes]


class DocumentService:
    """A workspace's documents: upload, list, read, download, delete and reindex.

    Methods take the caller's `Membership` (from `WorkspaceService.authorize`), so the
    workspace id always comes from a verified membership. Any member may do everything.
    Stored files and indexing messages follow the request transaction through
    `TransactionHooks`: a worker never sees a document that was not committed.
    """

    def __init__(
        self,
        *,
        documents: DocumentRepository,
        storage: FileStorage,
        hooks: TransactionHooks,
        queue: IndexingQueue,
        max_upload_bytes: int,
    ) -> None:
        self._documents = documents
        self._storage = storage
        self._hooks = hooks
        self._queue = queue
        self._max_upload_bytes = max_upload_bytes

    async def upload(
        self, actor: Membership, filename: str, chunks: AsyncIterator[bytes]
    ) -> Document:
        """Validate and store the file, then record it as `pending`.

        Nothing stays stored if validation fails, the content is a duplicate
        (`ConflictError`), or the transaction does not commit.
        """
        name = check_filename(filename)
        document_id = uuid.uuid4()
        key = storage_key(actor.workspace_id, document_id)
        inspector = UploadInspector(name.extension, max_bytes=self._max_upload_bytes)
        try:
            await self._storage.save(key, _inspected(chunks, inspector))
        except BaseException:
            await self._discard(key)
            raise
        # From here on, any failure (the insert, the commit) rolls the transaction back.
        self._hooks.after_rollback(partial(self._discard, key))

        context = {
            "workspace_id": str(actor.workspace_id),
            "document_id": str(document_id),
            "size_bytes": inspector.size_bytes,
        }
        try:
            document = await self._documents.add(
                actor.workspace_id,
                document_id=document_id,
                filename=name.filename,
                content_type=name.content_type,
                size_bytes=inspector.size_bytes,
                sha256=inspector.sha256,
                uploaded_by=actor.user_id,
            )
        except ConflictError:
            logger.info("duplicate document rejected", extra={**context, "status": "duplicate"})
            raise
        self._hooks.after_commit(partial(self._enqueue, actor.workspace_id, document_id))
        logger.info("document uploaded", extra={**context, "status": document.status.value})
        return document

    async def list_documents(
        self, actor: Membership, *, status: DocumentStatus | None, limit: int, offset: int
    ) -> DocumentPage:
        return await self._documents.list_documents(
            actor.workspace_id, status=status, limit=limit, offset=offset
        )

    async def get(self, actor: Membership, document_id: uuid.UUID) -> Document:
        document = await self._documents.get(actor.workspace_id, document_id)
        if document is None:
            raise _not_found()
        return document

    async def download(self, actor: Membership, document_id: uuid.UUID) -> DocumentDownload:
        """The document and its bytes.

        The first chunk is read here, so a missing file is `NotFoundError` before a
        response starts.
        """
        document = await self.get(actor, document_id)
        chunks = self._storage.open(storage_key(actor.workspace_id, document_id))
        try:
            first = await anext(chunks)
        except NotFoundError:
            logger.warning(
                "stored file missing",
                extra={"workspace_id": str(actor.workspace_id), "document_id": str(document_id)},
            )
            raise _not_found() from None
        return DocumentDownload(document=document, chunks=_chain(first, chunks))

    async def delete(self, actor: Membership, document_id: uuid.UUID) -> None:
        """Delete the row now and the file once the transaction commits.

        If deleting the file fails, it is logged and the file is left behind: an orphan
        file is acceptable, an orphan row is not.
        """
        document = await self.get(actor, document_id)
        if not await self._documents.delete(actor.workspace_id, document_id):
            raise _not_found()  # deleted concurrently
        self._hooks.after_commit(
            partial(self._discard, storage_key(actor.workspace_id, document_id))
        )
        logger.info(
            "document deleted",
            extra={
                "workspace_id": str(actor.workspace_id),
                "document_id": str(document_id),
                "size_bytes": document.size_bytes,
                "status": document.status.value,
            },
        )

    async def reindex(self, actor: Membership, document_id: uuid.UUID) -> Document:
        """Set the document `pending` again and queue it once the transaction commits.

        Any status but `processing` (`ConflictError("document_processing")`). A `ready`
        document keeps its chunks, still searchable, until the new run replaces them.
        """
        document = await self._documents.mark_pending(actor.workspace_id, document_id)
        if document is None:
            await self.get(actor, document_id)  # NotFoundError if there is no such document
            raise ConflictError(
                "The document is being indexed right now; try again when it is done.",
                code="document_processing",
            )
        self._hooks.after_commit(partial(self._enqueue, actor.workspace_id, document_id))
        logger.info(
            "document reindex requested",
            extra={
                "workspace_id": str(actor.workspace_id),
                "document_id": str(document_id),
                "status": document.status.value,
            },
        )
        return document

    async def _enqueue(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> None:
        """Best effort, after commit: on failure the document stays `pending` and is logged;
        a member recovers it with reindex."""
        try:
            await self._queue.enqueue(workspace_id, document_id)
        except Exception:
            logger.warning(
                "could not enqueue indexing",
                extra={"workspace_id": str(workspace_id), "document_id": str(document_id)},
                exc_info=True,
            )

    async def _discard(self, key: str) -> None:
        """Best-effort removal of a stored file; a failure is logged by key, never raised."""
        try:
            await self._storage.delete(key)
        except Exception:
            logger.warning(
                "could not delete stored file", extra={"storage_key": key}, exc_info=True
            )
