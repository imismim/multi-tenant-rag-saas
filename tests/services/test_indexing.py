"""IndexingService with fake repositories, storage and embedder. No Docker."""

import hashlib
import logging
import uuid
from typing import Any

import pytest

from app.domain.entities import Document, DocumentStatus, NewChunk
from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.services.documents import storage_key
from app.services.indexing import IndexingService
from tests.fakes import (
    FakeChunkRepository,
    FakeDocumentRepository,
    FakeEmbedder,
    FakeFileStorage,
    FakeTransactions,
)
from tests.pdf_builder import make_pdf

PROCESSING, READY, FAILED = DocumentStatus.PROCESSING, DocumentStatus.READY, DocumentStatus.FAILED
SIZE, OVERLAP, MAX_CHUNKS = 100, 20, 10
TEXT = "\n\n".join(f"Paragraph {i}: " + "words " * 10 for i in range(5))  # 5 chunks of ~75


@pytest.fixture
def documents() -> FakeDocumentRepository:
    return FakeDocumentRepository()


@pytest.fixture
def chunks() -> FakeChunkRepository:
    return FakeChunkRepository()


@pytest.fixture
def storage() -> FakeFileStorage:
    return FakeFileStorage()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def transactions(
    documents: FakeDocumentRepository, chunks: FakeChunkRepository
) -> FakeTransactions:
    return FakeTransactions(documents, chunks)


@pytest.fixture
def service(
    transactions: FakeTransactions, storage: FakeFileStorage, embedder: FakeEmbedder
) -> IndexingService:
    return IndexingService(
        transaction=transactions,
        storage=storage,
        embedder=embedder,
        chunk_size=SIZE,
        chunk_overlap=OVERLAP,
        max_chunks=MAX_CHUNKS,
    )


async def stored_document(
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    content: bytes,
    filename: str = "notes.txt",
    content_type: str = "text/plain",
) -> Document:
    """A pending document whose file is in storage, as an upload leaves it."""
    workspace_id = uuid.uuid4()
    document = await documents.add(
        workspace_id,
        document_id=uuid.uuid4(),
        filename=filename,
        content_type=content_type,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        uploaded_by=None,
    )
    storage.files[storage_key(workspace_id, document.id)] = content
    return document


def current(documents: FakeDocumentRepository, document: Document) -> Document:
    return documents.documents[document.id]


def stored_chunks(chunks: FakeChunkRepository, document: Document) -> list[NewChunk]:
    return chunks.chunks.get((document.workspace_id, document.id), [])


# --- Success ---


async def test_text_document_becomes_ready_with_its_chunks(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())

    await service.index(document.workspace_id, document.id)

    indexed = current(documents, document)
    assert documents.status_history[document.id] == [PROCESSING, READY]
    assert (indexed.chunk_count, indexed.error_message) == (5, None)
    assert indexed.indexed_at is not None
    saved = stored_chunks(chunks, document)
    assert [c.ordinal for c in saved] == [0, 1, 2, 3, 4]
    assert {c.page for c in saved} == {None}
    assert [c.text for c in saved] == [text for call in embedder.calls for text in call]
    assert all(c.embedding == [float(len(c.text))] * 4 for c in saved)


async def test_pdf_chunks_keep_their_page_numbers(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
) -> None:
    pdf = make_pdf(["Page one text.", "", "Page three text."])
    document = await stored_document(documents, storage, pdf, "a.pdf", "application/pdf")

    await service.index(document.workspace_id, document.id)

    assert [(c.ordinal, c.page, c.text) for c in stored_chunks(chunks, document)] == [
        (0, 1, "Page one text."),
        (1, 3, "Page three text."),
    ]
    assert current(documents, document).chunk_count == 2


async def test_indexing_again_replaces_the_chunks_and_never_duplicates_them(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    await service.index(document.workspace_id, document.id)
    first = stored_chunks(chunks, document)

    await service.index(document.workspace_id, document.id)

    assert stored_chunks(chunks, document) == first
    assert current(documents, document).chunk_count == len(first)


async def test_a_processing_document_is_claimed_again(
    service: IndexingService, documents: FakeDocumentRepository, storage: FakeFileStorage
) -> None:
    """A redelivered message after a worker crash finds the document still `processing`."""
    document = await stored_document(documents, storage, TEXT.encode())
    await documents.claim(document.workspace_id, document.id)

    await service.index(document.workspace_id, document.id)

    assert current(documents, document).status is READY


async def test_no_transaction_is_open_while_reading_parsing_or_embedding(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
    transactions: FakeTransactions,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    open_during_embedding: list[bool] = []
    embedder.on_call = lambda: open_during_embedding.append(transactions.open)

    await service.index(document.workspace_id, document.id)

    assert open_during_embedding == [False]
    assert transactions.count == 2  # claim, then write


# --- Missing documents ---


async def test_unknown_document_is_ignored(
    service: IndexingService, embedder: FakeEmbedder, transactions: FakeTransactions
) -> None:
    await service.index(uuid.uuid4(), uuid.uuid4())

    assert embedder.calls == []
    assert transactions.count == 1


async def test_ids_from_different_workspaces_do_nothing(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    elsewhere = await stored_document(documents, storage, b"another workspace's file")

    await service.index(elsewhere.workspace_id, document.id)

    assert current(documents, document) == document
    assert embedder.calls == []


async def test_a_document_deleted_while_embedding_is_not_written(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    embedder.on_call = lambda: documents.documents.pop(document.id)

    await service.index(document.workspace_id, document.id)

    assert chunks.chunks == {}
    assert document.id not in documents.documents


# --- Permanent failures ---


async def fail_reason(
    service: IndexingService, documents: FakeDocumentRepository, document: Document
) -> str | None:
    await service.index(document.workspace_id, document.id)
    failed = current(documents, document)
    assert documents.status_history[document.id] == [PROCESSING, FAILED]
    assert (failed.chunk_count, failed.indexed_at) == (None, None)
    return failed.error_message


async def test_too_many_chunks_fails_before_anything_is_embedded(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> None:
    document = await stored_document(documents, storage, b"x" * (SIZE * MAX_CHUNKS + 1))

    assert await fail_reason(service, documents, document) == (
        "The document is too large to index: 11 chunks, the limit is 10."
    )
    assert embedder.calls == []


async def test_a_missing_stored_file_fails(
    service: IndexingService, documents: FakeDocumentRepository, storage: FakeFileStorage
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    storage.files.clear()

    assert await fail_reason(service, documents, document) == "The stored file is missing."


@pytest.mark.parametrize(
    ("content", "content_type", "message"),
    [
        (b"%PDF-1.7 broken", "application/pdf", "The file could not be read as a PDF."),
        (
            make_pdf(["", ""]),
            "application/pdf",
            "The PDF has no extractable text (it may be a scanned image).",
        ),
        (b"  \n\n ", "text/markdown", "The document contains no text."),
    ],
)
async def test_unreadable_files_fail_with_a_message(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
    content: bytes,
    content_type: str,
    message: str,
) -> None:
    document = await stored_document(documents, storage, content, content_type=content_type)

    assert await fail_reason(service, documents, document) == message
    assert embedder.calls == []


async def test_a_rejection_by_the_embedding_service_fails_with_its_message(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    embedder.fail_with = PermanentFailureError("The embedding service rejected the API key.")

    assert await fail_reason(service, documents, document) == (
        "The embedding service rejected the API key."
    )


async def test_a_failed_reindex_deletes_the_earlier_chunks(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    await service.index(document.workspace_id, document.id)
    storage.files.clear()

    await service.index(document.workspace_id, document.id)

    assert current(documents, document).status is FAILED
    assert stored_chunks(chunks, document) == []


# --- Transient and unexpected errors propagate (the task decides) ---


@pytest.mark.parametrize(
    "error", [TemporaryFailureError("The embedding service is unavailable."), RuntimeError("bug")]
)
async def test_other_errors_propagate_and_keep_the_earlier_chunks(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
    error: Exception,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    await service.index(document.workspace_id, document.id)
    earlier = stored_chunks(chunks, document)
    embedder.fail_with = error

    with pytest.raises(type(error)):
        await service.index(document.workspace_id, document.id)

    assert current(documents, document).status is PROCESSING
    assert stored_chunks(chunks, document) == earlier


# --- mark_failed (used by the task after retries, time limits and internal errors) ---


async def test_mark_failed_records_the_message_and_deletes_the_chunks(
    service: IndexingService,
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())
    await service.index(document.workspace_id, document.id)

    await service.mark_failed(document.workspace_id, document.id, "Indexing took too long.")

    failed = current(documents, document)
    assert (failed.status, failed.error_message) == (FAILED, "Indexing took too long.")
    assert stored_chunks(chunks, document) == []


async def test_mark_failed_of_a_missing_document_does_nothing(
    service: IndexingService, documents: FakeDocumentRepository, storage: FakeFileStorage
) -> None:
    document = await stored_document(documents, storage, TEXT.encode())

    await service.mark_failed(uuid.uuid4(), document.id, "no")
    await service.mark_failed(document.workspace_id, uuid.uuid4(), "no")

    assert current(documents, document) == document


# --- Logging ---


def records(caplog: pytest.LogCaptureFixture, message: str) -> list[dict[str, Any]]:
    return [vars(r) for r in caplog.records if r.getMessage() == message]


async def test_claim_and_ready_are_logged_with_ids_and_metrics(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    document = await stored_document(documents, storage, TEXT.encode())

    await service.index(document.workspace_id, document.id, attempt=2)

    [claimed] = records(caplog, "indexing claimed")
    [ready] = records(caplog, "indexing ready")
    for fields in (claimed, ready):
        assert fields["workspace_id"] == str(document.workspace_id)
        assert fields["document_id"] == str(document.id)
        assert fields["attempt"] == 2
    assert (claimed["status"], ready["status"]) == ("processing", "ready")
    assert ready["chunk_count"] == 5
    assert isinstance(ready["duration_ms"], int)


async def test_failures_are_logged_without_document_text_or_filename(
    service: IndexingService,
    documents: FakeDocumentRepository,
    storage: FakeFileStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret = b"%PDF-1.7 TOP SECRET payroll figures"
    document = await stored_document(
        documents, storage, secret, "Payroll-2026.pdf", "application/pdf"
    )

    await service.index(document.workspace_id, document.id)

    [failed] = records(caplog, "indexing failed")
    assert failed["status"] == "failed"
    assert failed["error_code"] == "indexing_failed"
    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "TOP SECRET" not in logged
    assert "Payroll" not in logged
