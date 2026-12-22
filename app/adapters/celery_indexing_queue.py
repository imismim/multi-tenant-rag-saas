"""`IndexingQueue` on Celery: publishes `index_document` messages for the worker.

Uses a Celery client of its own and sends the task by name, so the web app never imports
the worker's code. Publishing is blocking, so it runs in a thread, with a short bounded
retry: a broker outage fails the call in about a second instead of hanging the request.

Celery prefers the `CELERY_BROKER_URL` environment variable to the URL passed in; that is
the same variable `Settings.celery_broker_url` reads first, so the two always agree.
"""

import asyncio
import uuid

from celery import Celery

from app.domain.indexing import INDEX_DOCUMENT_TASK, INDEXING_QUEUE

# About one second in total: up to 3 connection attempts, 0.2 s then 0.5 s apart.
_RETRY_POLICY = {"max_retries": 2, "interval_start": 0.2, "interval_step": 0.3, "interval_max": 0.5}
_CONNECT_TIMEOUT_SECONDS = 0.5


class CeleryIndexingQueue:
    def __init__(self, broker_url: str) -> None:
        self._celery = Celery("rag-producer", broker=broker_url, set_as_current=False)
        self._celery.conf.update(
            task_serializer="json",
            broker_connection_timeout=_CONNECT_TIMEOUT_SECONDS,
            broker_connection_retry=False,
        )

    async def enqueue(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> None:
        await asyncio.to_thread(self._publish, str(workspace_id), str(document_id))

    def _publish(self, workspace_id: str, document_id: str) -> None:
        self._celery.send_task(
            INDEX_DOCUMENT_TASK,
            kwargs={"workspace_id": workspace_id, "document_id": document_id},
            queue=INDEXING_QUEUE,
            retry=True,
            retry_policy=_RETRY_POLICY,
        )
