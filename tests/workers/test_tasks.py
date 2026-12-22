"""Mechanics of the `index_document` task: retries, time limits and errors. Fakes only."""

import hashlib
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import Settings
from app.domain.entities import Document, DocumentStatus
from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.services.documents import storage_key
from app.services.indexing import IndexingService
from app.workers.tasks import retry_delay, run_index_document
from tests.fakes import (
    FakeChunkRepository,
    FakeDocumentRepository,
    FakeEmbedder,
    FakeFileStorage,
    FakeTransactions,
)

MAX_ATTEMPTS, BACKOFF_CAP, TIME_LIMIT = 5, 600, 900
UNAVAILABLE = TemporaryFailureError("The embedding service is unavailable.")


class RetryRequested(Exception):  # noqa: N818  (mirrors Celery's `Retry`)
    def __init__(self, cause: Exception, delay: float) -> None:
        super().__init__(cause, delay)
        self.cause = cause
        self.delay = delay


def request_retry(cause: Exception, delay: float) -> BaseException:
    """Stands in for `Task.retry`, which raises an exception the worker understands."""
    return RetryRequested(cause, delay)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://unused@localhost/unused",
        redis_url="redis://localhost:6379/0",
        jwt_secret="x" * 32,
        celery_broker_url="memory://",
        indexing_max_attempts=MAX_ATTEMPTS,
        indexing_retry_backoff_max_seconds=BACKOFF_CAP,
        indexing_time_limit_seconds=TIME_LIMIT,
    )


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
def service_scope(
    documents: FakeDocumentRepository,
    chunks: FakeChunkRepository,
    storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> Callable[[], AbstractAsyncContextManager[IndexingService]]:
    @asynccontextmanager
    async def scope() -> AsyncIterator[IndexingService]:
        yield IndexingService(
            transaction=FakeTransactions(documents, chunks),
            storage=storage,
            embedder=embedder,
            chunk_size=200,
            chunk_overlap=20,
            max_chunks=100,
        )

    return scope


@pytest.fixture
async def document(documents: FakeDocumentRepository, storage: FakeFileStorage) -> Document:
    content = b"Some text worth indexing."
    workspace_id = uuid.uuid4()
    added = await documents.add(
        workspace_id,
        document_id=uuid.uuid4(),
        filename="notes.txt",
        content_type="text/plain",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        uploaded_by=None,
    )
    storage.files[storage_key(workspace_id, added.id)] = content
    return added


Run = Callable[..., None]


@pytest.fixture
def run(
    settings: Settings,
    service_scope: Callable[[], AbstractAsyncContextManager[IndexingService]],
    document: Document,
) -> Run:
    """Run the task's body synchronously, as a worker process does."""

    def run(attempt: int = 1, workspace_id: str = "", document_id: str = "") -> None:
        run_index_document(
            workspace_id or str(document.workspace_id),
            document_id or str(document.id),
            attempt=attempt,
            settings=settings,
            service_scope=service_scope,
            retry=request_retry,
        )

    return run


def status_of(documents: FakeDocumentRepository, document: Document) -> tuple[str, str | None]:
    current = documents.documents[document.id]
    return current.status.value, current.error_message


def test_success_marks_the_document_ready(
    run: Run, documents: FakeDocumentRepository, document: Document
) -> None:
    run()

    assert status_of(documents, document) == ("ready", None)


@pytest.mark.parametrize("attempt", range(1, MAX_ATTEMPTS))
def test_a_transient_error_retries_with_backoff(
    run: Run,
    documents: FakeDocumentRepository,
    embedder: FakeEmbedder,
    document: Document,
    attempt: int,
) -> None:
    embedder.fail_with = UNAVAILABLE

    with pytest.raises(RetryRequested) as exc_info:
        run(attempt=attempt)

    assert exc_info.value.cause is UNAVAILABLE
    assert 0 <= exc_info.value.delay <= min(2**attempt, BACKOFF_CAP)
    assert documents.documents[document.id].status is DocumentStatus.PROCESSING


def test_after_the_last_attempt_the_document_fails_and_the_error_is_raised(
    run: Run, documents: FakeDocumentRepository, embedder: FakeEmbedder, document: Document
) -> None:
    embedder.fail_with = UNAVAILABLE

    with pytest.raises(TemporaryFailureError):
        run(attempt=MAX_ATTEMPTS)

    assert status_of(documents, document) == (
        "failed",
        "Indexing failed after 5 attempts: the embedding service or database was unavailable.",
    )


def test_a_permanent_error_fails_at_once_without_a_retry(
    run: Run, documents: FakeDocumentRepository, embedder: FakeEmbedder, document: Document
) -> None:
    embedder.fail_with = PermanentFailureError("The embedding service rejected the request.")

    run()  # ends normally: the message is acknowledged, there is nothing to retry

    assert status_of(documents, document) == (
        "failed",
        "The embedding service rejected the request.",
    )
    assert len(embedder.calls) == 1


def test_an_unexpected_error_fails_the_document_and_is_reraised(
    run: Run,
    documents: FakeDocumentRepository,
    embedder: FakeEmbedder,
    document: Document,
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder.fail_with = KeyError("bug")

    with pytest.raises(KeyError):
        run()

    assert status_of(documents, document) == (
        "failed",
        "Indexing failed because of an internal error.",
    )
    [record] = [r for r in caplog.records if r.getMessage() == "indexing failed"]
    assert record.exc_info is not None  # the traceback is logged
    assert vars(record)["document_id"] == str(document.id)


def test_exceeding_the_soft_time_limit_fails_the_document(
    run: Run, documents: FakeDocumentRepository, embedder: FakeEmbedder, document: Document
) -> None:
    embedder.fail_with = SoftTimeLimitExceeded()

    run()

    assert status_of(documents, document) == ("failed", "Indexing took longer than 900 seconds.")


def test_if_marking_the_failure_fails_too_the_original_error_is_raised(
    run: Run,
    documents: FakeDocumentRepository,
    embedder: FakeEmbedder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    embedder.fail_with = KeyError("bug")

    async def database_down(*_: object, **__: object) -> None:
        raise TemporaryFailureError("The database is unavailable.")

    documents.mark_failed = database_down  # type: ignore[method-assign]

    with pytest.raises(KeyError):
        run()

    assert any(r.getMessage() == "could not mark the document failed" for r in caplog.records)


def test_ids_that_are_not_uuids_are_logged_and_dropped(
    run: Run, embedder: FakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    run(workspace_id="not-a-uuid", document_id="../../etc")

    assert embedder.calls == []
    assert any(r.getMessage() == "indexing task with invalid ids" for r in caplog.records)


def test_retries_are_logged_with_the_attempt(
    run: Run, embedder: FakeEmbedder, document: Document, caplog: pytest.LogCaptureFixture
) -> None:
    embedder.fail_with = UNAVAILABLE

    with pytest.raises(RetryRequested):
        run(attempt=2)

    [record] = [r for r in caplog.records if r.getMessage() == "indexing retry"]
    fields = vars(record)
    assert (fields["attempt"], fields["status"]) == (2, "retrying")
    assert fields["document_id"] == str(document.id)


# --- Backoff ---


@pytest.mark.parametrize(
    ("attempt", "ceiling"), [(1, 2), (2, 4), (5, 32), (9, 512), (10, 600), (30, 600)]
)
def test_backoff_is_exponential_with_full_jitter_and_capped(attempt: int, ceiling: int) -> None:
    assert retry_delay(attempt, cap=600, random=lambda: 0.0) == 0
    assert retry_delay(attempt, cap=600, random=lambda: 1.0) == ceiling
    assert retry_delay(attempt, cap=600, random=lambda: 0.5) == ceiling / 2
