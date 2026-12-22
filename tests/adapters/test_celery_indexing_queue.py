"""CeleryIndexingQueue on kombu's in-memory transport. No broker, no network."""

import json
import time
import uuid
from typing import Any

import pytest
from kombu import Connection

from app.adapters.celery_indexing_queue import CeleryIndexingQueue


def next_message(queue: str) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Headers, decoded body and delivery info of the next message on `queue`."""
    with Connection("memory://") as connection:
        simple = connection.SimpleQueue(queue)
        try:
            message = simple.get(timeout=1)
            message.ack()
            return message.headers, json.loads(message.body), message.delivery_info
        finally:
            simple.close()


async def test_publishes_index_document_with_ids_only_to_the_indexing_queue() -> None:
    workspace_id, document_id = uuid.uuid4(), uuid.uuid4()

    await CeleryIndexingQueue("memory://").enqueue(workspace_id, document_id)

    headers, body, delivery = next_message("indexing")
    assert headers["task"] == "index_document"
    args, kwargs, _ = body
    assert args == []
    assert kwargs == {"workspace_id": str(workspace_id), "document_id": str(document_id)}
    assert delivery["routing_key"] == "indexing"


async def test_each_enqueue_is_one_message() -> None:
    queue = CeleryIndexingQueue("memory://")
    ids = [(uuid.uuid4(), uuid.uuid4()) for _ in range(2)]

    for workspace_id, document_id in ids:
        await queue.enqueue(workspace_id, document_id)

    received = [next_message("indexing")[1][1] for _ in ids]
    assert received == [{"workspace_id": str(w), "document_id": str(d)} for w, d in ids]


async def test_an_unreachable_broker_fails_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A broker outage must not hang the request that enqueues."""
    # Celery prefers this variable to the URL it is given; it must not mask the bad URL.
    monkeypatch.delenv("CELERY_BROKER_URL", raising=False)
    queue = CeleryIndexingQueue("amqp://guest:guest@127.0.0.1:1//")  # refused at once
    started = time.monotonic()

    with pytest.raises(Exception):  # noqa: B017  (kombu's error type is an implementation detail)
        await queue.enqueue(uuid.uuid4(), uuid.uuid4())

    assert time.monotonic() - started < 3
