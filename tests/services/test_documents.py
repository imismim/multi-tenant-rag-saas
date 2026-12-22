"""DocumentService with fake storage and an in-memory repository. No Docker."""

import hashlib
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from app.domain.entities import DocumentStatus, Membership, WorkspaceRole
from app.domain.errors import (
    ConflictError,
    DomainError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.repositories.documents import DocumentRepository
from app.services.documents import DocumentService
from app.services.transaction import TransactionHooks
from tests.fakes import FakeDocumentRepository, FakeFileStorage, FakeIndexingQueue

MAX = 1000
PDF = b"%PDF-1.7\n" + b"x" * 100


def member(workspace_id: uuid.UUID | None = None) -> Membership:
    return Membership(
        workspace_id=workspace_id or uuid.uuid4(),
        user_id=uuid.uuid4(),
        role=WorkspaceRole.MEMBER,
        created_at=datetime.now(UTC),
    )


async def stream(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def disconnecting_stream() -> AsyncIterator[bytes]:
    yield b"first part "
    raise ConnectionError("client disconnected")


class UndeletableStorage(FakeFileStorage):
    async def delete(self, key: str) -> None:
        raise OSError("disk unavailable")


@pytest.fixture
def storage() -> FakeFileStorage:
    return FakeFileStorage()


@pytest.fixture
def documents() -> FakeDocumentRepository:
    return FakeDocumentRepository()


@pytest.fixture
def hooks() -> TransactionHooks:
    return TransactionHooks()


@pytest.fixture
def queue() -> FakeIndexingQueue:
    return FakeIndexingQueue()


def make_service(
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    hooks: TransactionHooks,
    queue: FakeIndexingQueue | None = None,
) -> DocumentService:
    return DocumentService(
        # The fake mirrors DocumentRepository's interface; see tests/fakes.py.
        documents=cast(DocumentRepository, documents),
        storage=storage,
        hooks=hooks,
        queue=queue or FakeIndexingQueue(),
        max_upload_bytes=MAX,
    )


@pytest.fixture
def service(
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    hooks: TransactionHooks,
    queue: FakeIndexingQueue,
) -> DocumentService:
    return make_service(documents, storage, hooks, queue)


# --- Upload ---


async def test_upload_stores_the_file_under_an_id_based_key_and_records_it(
    service: DocumentService, storage: FakeFileStorage, documents: FakeDocumentRepository
) -> None:
    actor = member()

    document = await service.upload(actor, "../secret/Report.PDF", stream(PDF[:4], PDF[4:]))

    assert storage.files == {f"{actor.workspace_id}/{document.id}": PDF}
    assert document.workspace_id == actor.workspace_id
    assert document.filename == "Report.PDF"
    assert document.content_type == "application/pdf"
    assert document.size_bytes == len(PDF)
    assert document.sha256 == hashlib.sha256(PDF).hexdigest()
    assert document.status is DocumentStatus.PENDING
    assert document.uploaded_by == actor.user_id
    assert documents.documents == {document.id: document}


@pytest.mark.parametrize(
    ("filename", "chunks", "error", "code"),
    [
        ("notes.docx", (b"text",), UnsupportedMediaTypeError, "unsupported_file_type"),
        ("a" * 300 + ".txt", (b"text",), InvalidInputError, "validation_error"),
        ("big.txt", (b"a" * 600, b"b" * 401), PayloadTooLargeError, "file_too_large"),
        ("empty.md", (), InvalidInputError, "empty_file"),
        ("fake.pdf", (b"<html>", b"</html>"), UnsupportedMediaTypeError, "unsupported_file_type"),
        ("short.pdf", (b"%PDF",), UnsupportedMediaTypeError, "unsupported_file_type"),
        ("latin1.txt", (b"ok ", b"caf\xe9"), UnsupportedMediaTypeError, "unsupported_file_type"),
        ("nul.md", (b"# ok\n", b"\x00"), UnsupportedMediaTypeError, "unsupported_file_type"),
        ("cut.txt", (b"ends in \xc3",), UnsupportedMediaTypeError, "unsupported_file_type"),
    ],
)
async def test_every_validation_failure_leaves_nothing_stored(
    service: DocumentService,
    storage: FakeFileStorage,
    documents: FakeDocumentRepository,
    filename: str,
    chunks: tuple[bytes, ...],
    error: type[DomainError],
    code: str,
) -> None:
    with pytest.raises(error) as exc_info:
        await service.upload(member(), filename, stream(*chunks))

    assert exc_info.value.code == code
    assert storage.files == {}
    assert documents.documents == {}


async def test_exactly_max_bytes_is_accepted(service: DocumentService) -> None:
    document = await service.upload(member(), "big.txt", stream(b"a" * MAX))

    assert document.size_bytes == MAX


async def test_failing_upload_stream_leaves_nothing_stored(
    service: DocumentService, storage: FakeFileStorage
) -> None:
    with pytest.raises(ConnectionError):
        await service.upload(member(), "notes.txt", disconnecting_stream())

    assert storage.files == {}


async def test_duplicate_is_a_conflict_and_its_file_goes_with_the_rollback(
    service: DocumentService, storage: FakeFileStorage, hooks: TransactionHooks
) -> None:
    actor = member()
    original = await service.upload(actor, "a.txt", stream(b"same"))
    await hooks.committed()

    with pytest.raises(ConflictError) as exc_info:
        await service.upload(actor, "b.txt", stream(b"same"))
    await hooks.rolled_back()

    assert exc_info.value.code == "duplicate_document"
    assert str(original.id) in exc_info.value.message
    assert storage.files == {f"{actor.workspace_id}/{original.id}": b"same"}


async def test_same_content_in_another_workspace_is_allowed(service: DocumentService) -> None:
    await service.upload(member(), "a.txt", stream(b"same"))

    assert (await service.upload(member(), "a.txt", stream(b"same"))).size_bytes == 4


async def test_stored_file_is_removed_if_the_transaction_rolls_back(
    service: DocumentService, storage: FakeFileStorage, hooks: TransactionHooks
) -> None:
    await service.upload(member(), "a.txt", stream(b"content"))

    await hooks.rolled_back()

    assert storage.files == {}


async def test_stored_file_is_kept_once_the_transaction_commits(
    service: DocumentService, storage: FakeFileStorage, hooks: TransactionHooks
) -> None:
    await service.upload(member(), "a.txt", stream(b"content"))

    await hooks.committed()

    assert list(storage.files.values()) == [b"content"]


async def test_upload_logs_ids_but_never_the_filename_or_content(
    service: DocumentService, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    actor = member()

    document = await service.upload(actor, "Confidential-Plan.txt", stream(b"top secret"))

    record = next(r for r in caplog.records if r.getMessage() == "document uploaded")
    fields: dict[str, Any] = vars(record)
    assert fields["workspace_id"] == str(actor.workspace_id)
    assert fields["document_id"] == str(document.id)
    assert fields["size_bytes"] == 10
    assert fields["status"] == "pending"
    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "Confidential" not in logged
    assert "top secret" not in logged


# --- Read ---


async def test_get_and_list_stay_in_the_workspace(service: DocumentService) -> None:
    actor, outsider = member(), member()
    document = await service.upload(actor, "a.txt", stream(b"content"))

    assert await service.get(actor, document.id) == document
    with pytest.raises(NotFoundError):
        await service.get(outsider, document.id)
    page = await service.list_documents(outsider, status=None, limit=50, offset=0)
    assert (page.items, page.total) == ([], 0)
    page = await service.list_documents(actor, status=None, limit=50, offset=0)
    assert (page.items, page.total) == ([document], 1)


async def test_download_streams_the_stored_bytes(service: DocumentService) -> None:
    actor = member()
    document = await service.upload(actor, "a.pdf", stream(PDF))

    download = await service.download(actor, document.id)

    assert download.document == document
    assert b"".join([chunk async for chunk in download.chunks]) == PDF


async def test_download_of_another_workspaces_document_is_not_found(
    service: DocumentService,
) -> None:
    document = await service.upload(member(), "a.pdf", stream(PDF))

    with pytest.raises(NotFoundError):
        await service.download(member(), document.id)


async def test_download_with_missing_file_is_not_found_before_streaming(
    service: DocumentService, storage: FakeFileStorage
) -> None:
    actor = member()
    document = await service.upload(actor, "a.pdf", stream(PDF))
    storage.files.clear()

    with pytest.raises(NotFoundError):
        await service.download(actor, document.id)


# --- Delete ---


async def test_delete_removes_the_row_now_and_the_file_after_commit(
    service: DocumentService,
    storage: FakeFileStorage,
    documents: FakeDocumentRepository,
    hooks: TransactionHooks,
) -> None:
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))
    await hooks.committed()

    await service.delete(actor, document.id)

    assert documents.documents == {}
    assert storage.files != {}  # never an orphan row: the file waits for the commit
    await hooks.committed()
    assert storage.files == {}


async def test_delete_keeps_the_file_if_the_transaction_rolls_back(
    service: DocumentService, storage: FakeFileStorage, hooks: TransactionHooks
) -> None:
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))
    await hooks.committed()

    await service.delete(actor, document.id)
    await hooks.rolled_back()

    assert list(storage.files.values()) == [b"content"]


async def test_delete_of_unknown_or_foreign_document_is_not_found(
    service: DocumentService, storage: FakeFileStorage, hooks: TransactionHooks
) -> None:
    document = await service.upload(member(), "a.txt", stream(b"content"))
    await hooks.committed()

    with pytest.raises(NotFoundError):
        await service.delete(member(), document.id)
    with pytest.raises(NotFoundError):
        await service.delete(member(), uuid.uuid4())
    await hooks.committed()

    assert list(storage.files.values()) == [b"content"]


async def test_failure_to_delete_a_file_after_commit_is_logged_not_raised(
    documents: FakeDocumentRepository,
    hooks: TransactionHooks,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = make_service(documents, UndeletableStorage(), hooks)
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))
    await hooks.committed()

    await service.delete(actor, document.id)
    await hooks.committed()

    record = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert vars(record)["storage_key"] == f"{actor.workspace_id}/{document.id}"


# --- Indexing ---


async def test_upload_enqueues_the_document_once_the_transaction_commits(
    service: DocumentService, hooks: TransactionHooks, queue: FakeIndexingQueue
) -> None:
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))

    assert queue.enqueued == []  # a worker must never see an uncommitted document
    await hooks.committed()
    assert queue.enqueued == [(actor.workspace_id, document.id)]


async def test_upload_that_rolls_back_enqueues_nothing(
    service: DocumentService, hooks: TransactionHooks, queue: FakeIndexingQueue
) -> None:
    await service.upload(member(), "a.txt", stream(b"content"))

    await hooks.rolled_back()

    assert queue.enqueued == []


async def test_duplicate_upload_enqueues_nothing(
    service: DocumentService, hooks: TransactionHooks, queue: FakeIndexingQueue
) -> None:
    actor = member()
    await service.upload(actor, "a.txt", stream(b"same"))
    await hooks.committed()
    queue.enqueued.clear()

    with pytest.raises(ConflictError):
        await service.upload(actor, "b.txt", stream(b"same"))
    await hooks.rolled_back()

    assert queue.enqueued == []


async def test_an_enqueue_failure_is_logged_and_the_document_stays_pending(
    service: DocumentService,
    documents: FakeDocumentRepository,
    hooks: TransactionHooks,
    queue: FakeIndexingQueue,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue.fail_with = ConnectionError("broker down")
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))

    await hooks.committed()  # does not raise

    assert documents.documents[document.id].status is DocumentStatus.PENDING
    [record] = [r for r in caplog.records if r.getMessage() == "could not enqueue indexing"]
    assert vars(record)["workspace_id"] == str(actor.workspace_id)
    assert vars(record)["document_id"] == str(document.id)


@pytest.mark.parametrize(
    "status", [DocumentStatus.PENDING, DocumentStatus.READY, DocumentStatus.FAILED]
)
async def test_reindex_resets_the_document_and_enqueues_it_after_commit(
    service: DocumentService,
    documents: FakeDocumentRepository,
    hooks: TransactionHooks,
    queue: FakeIndexingQueue,
    status: DocumentStatus,
) -> None:
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))
    await hooks.committed()
    queue.enqueued.clear()
    documents._update(actor.workspace_id, document.id, status=status, error_message="Old.")

    reindexed = await service.reindex(actor, document.id)

    assert (reindexed.status, reindexed.error_message) == (DocumentStatus.PENDING, None)
    assert queue.enqueued == []
    await hooks.committed()
    assert queue.enqueued == [(actor.workspace_id, document.id)]


async def test_reindex_while_processing_is_a_conflict(
    service: DocumentService,
    documents: FakeDocumentRepository,
    hooks: TransactionHooks,
    queue: FakeIndexingQueue,
) -> None:
    actor = member()
    document = await service.upload(actor, "a.txt", stream(b"content"))
    await hooks.committed()
    queue.enqueued.clear()
    await documents.claim(actor.workspace_id, document.id)

    with pytest.raises(ConflictError) as exc_info:
        await service.reindex(actor, document.id)
    await hooks.rolled_back()

    assert exc_info.value.code == "document_processing"
    assert documents.documents[document.id].status is DocumentStatus.PROCESSING
    assert queue.enqueued == []


async def test_reindex_of_unknown_or_foreign_document_is_not_found(
    service: DocumentService, hooks: TransactionHooks, queue: FakeIndexingQueue
) -> None:
    document = await service.upload(member(), "a.txt", stream(b"content"))
    await hooks.committed()
    queue.enqueued.clear()

    with pytest.raises(NotFoundError):
        await service.reindex(member(), document.id)
    with pytest.raises(NotFoundError):
        await service.reindex(member(), uuid.uuid4())
    await hooks.committed()

    assert queue.enqueued == []
