"""Celery tasks. Thin: they run a service and handle only Celery's retry and time-limit
mechanics."""

import asyncio
import random as random_module
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from functools import partial

from celery import Task
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import Settings
from app.core.logging import get_logger
from app.core.worker import get_worker_resources, indexing_service_scope
from app.domain.errors import TemporaryFailureError
from app.domain.indexing import INDEX_DOCUMENT_TASK
from app.services.indexing import IndexingService
from app.workers.celery_app import celery_app

logger = get_logger(__name__)

ServiceScope = Callable[[], AbstractAsyncContextManager[IndexingService]]
# Builds the exception that makes Celery deliver the task again after `delay` seconds.
Retry = Callable[[Exception, float], BaseException]

INTERNAL_ERROR = "Indexing failed because of an internal error."


def retry_delay(attempt: int, *, cap: int, random: Callable[[], float]) -> float:
    """Seconds to wait after failed attempt `attempt`: up to 2^attempt, capped, full jitter."""
    return random() * min(2**attempt, cap)


# Celery is untyped, so its decorators are too.
@celery_app.task(name=INDEX_DOCUMENT_TASK, bind=True, max_retries=None)  # type: ignore[untyped-decorator]
def index_document(self: Task, workspace_id: str, document_id: str) -> None:
    resources = get_worker_resources()
    run_index_document(
        workspace_id,
        document_id,
        attempt=self.request.retries + 1,
        settings=resources.settings,
        service_scope=partial(indexing_service_scope, resources),
        retry=lambda exc, delay: self.retry(exc=exc, countdown=delay),
    )


def run_index_document(
    workspace_id: str,
    document_id: str,
    *,
    attempt: int,
    settings: Settings,
    service_scope: ServiceScope,
    retry: Retry,
) -> None:
    """Index one document; ids arrive as strings and nothing else is trusted."""
    context: dict[str, object] = {
        "workspace_id": workspace_id,
        "document_id": document_id,
        "attempt": attempt,
    }
    try:
        workspace_uuid, document_uuid = uuid.UUID(workspace_id), uuid.UUID(document_id)
    except ValueError:
        logger.error("indexing task with invalid ids", extra={"attempt": attempt})
        return

    def fail(message: str) -> None:
        _mark_failed(service_scope, workspace_uuid, document_uuid, message, context)

    try:
        _run(service_scope, lambda s: s.index(workspace_uuid, document_uuid, attempt=attempt))
    except TemporaryFailureError as exc:
        if attempt >= settings.indexing_max_attempts:
            fail(
                f"Indexing failed after {attempt} attempts: "
                "the embedding service or database was unavailable."
            )
            logger.error("indexing failed", extra={**context, "status": "failed"})
            raise
        delay = retry_delay(
            attempt, cap=settings.indexing_retry_backoff_max_seconds, random=random_module.random
        )
        logger.warning(
            "indexing retry",
            extra={**context, "status": "retrying", "retry_in_seconds": round(delay, 1)},
        )
        raise retry(exc, delay) from exc
    except SoftTimeLimitExceeded:
        fail(f"Indexing took longer than {settings.indexing_time_limit_seconds} seconds.")
        logger.error("indexing failed", extra={**context, "status": "failed", "reason": "timeout"})
    except Exception:
        logger.exception("indexing failed", extra={**context, "status": "failed"})
        fail(INTERNAL_ERROR)
        raise


def _run(scope: ServiceScope, work: Callable[[IndexingService], Awaitable[None]]) -> None:
    """Run `work` in a new event loop, with a service whose resources live in that loop."""

    async def main() -> None:
        async with scope() as service:
            await work(service)

    asyncio.run(main())


def _mark_failed(
    scope: ServiceScope,
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    message: str,
    context: dict[str, object],
) -> None:
    """Best effort: if even this fails (the database is down), log it and carry on."""
    try:
        _run(scope, lambda s: s.mark_failed(workspace_id, document_id, message))
    except Exception:
        logger.exception("could not mark the document failed", extra=context)
