"""VoyageReranker against `httpx.MockTransport`. No network."""

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from app.adapters.voyage_reranker import VoyageReranker
from app.domain.errors import PermanentFailureError, TemporaryFailureError

API_KEY = "pa-test-key-not-real"
BASE_URL = "https://rerank.example.test/v1"
REJECTED_KEY = "The reranking service rejected the API key."
REJECTED_REQUEST = "The reranking service rejected the request."

Handler = Callable[[httpx.Request], httpx.Response]


def rerank_response(request: httpx.Request) -> httpx.Response:
    """Voyage-shaped success: sorted by descending score, as the real API does.

    Document i gets score (i + 1) / 10, so the last input scores highest.
    """
    count = len(json.loads(request.content)["documents"])
    data = [{"index": i, "relevance_score": (i + 1) / 10} for i in range(count)]
    data.sort(key=lambda item: item["relevance_score"], reverse=True)
    return httpx.Response(200, json={"object": "list", "data": data, "model": "rerank-2.5-lite"})


class Recorder:
    def __init__(self, handler: Handler) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


@pytest.fixture
async def make_reranker() -> AsyncIterator[Callable[[Handler], VoyageReranker]]:
    clients: list[httpx.AsyncClient] = []

    def make(handler: Handler) -> VoyageReranker:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        return VoyageReranker(
            client,
            api_key=API_KEY,
            base_url=BASE_URL + "/",
            model="rerank-2.5-lite",
            timeout_seconds=4,
        )

    yield make
    for client in clients:
        await client.aclose()


async def test_request_shape_and_scores_in_input_order(
    make_reranker: Callable[[Handler], VoyageReranker],
) -> None:
    recorder = Recorder(rerank_response)

    scores = await make_reranker(recorder).rerank("which one?", ["first", "second", "third"])

    assert scores == [0.1, 0.2, 0.3]  # input order, although the API sorts by score
    [request] = recorder.requests
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/rerank"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.extensions["timeout"]["read"] == 4
    assert json.loads(request.content) == {
        "query": "which one?",
        "documents": ["first", "second", "third"],
        "model": "rerank-2.5-lite",
        "truncation": True,
    }


async def test_no_texts_means_no_request(
    make_reranker: Callable[[Handler], VoyageReranker],
) -> None:
    recorder = Recorder(rerank_response)

    assert await make_reranker(recorder).rerank("query", []) == []
    assert recorder.requests == []


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "relevance_score": 0.5}],  # one score missing
        [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}],  # repeated
        [{"index": 0, "relevance_score": 0.5}, {"index": 2, "relevance_score": 0.4}],  # unknown
        [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": "high"}],
        [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": float("nan")}],
        [{"index": 0}, {"index": 1}],
    ],
)
async def test_a_response_that_does_not_match_the_request_is_permanent(
    make_reranker: Callable[[Handler], VoyageReranker], data: list[dict[str, Any]]
) -> None:
    # json.dumps, not `json=`: httpx refuses to encode NaN, which a broken server might send.
    body = json.dumps({"data": data}).encode()
    reranker = make_reranker(lambda _: httpx.Response(200, content=body))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await reranker.rerank("query", ["a", "b"])


async def test_a_body_that_is_not_json_is_permanent(
    make_reranker: Callable[[Handler], VoyageReranker],
) -> None:
    reranker = make_reranker(lambda _: httpx.Response(200, text="<html>"))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await reranker.rerank("query", ["a"])


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_rate_limits_and_server_errors_are_temporary(
    make_reranker: Callable[[Handler], VoyageReranker], status: int
) -> None:
    reranker = make_reranker(lambda _: httpx.Response(status, json={"detail": "busy"}))

    with pytest.raises(TemporaryFailureError):
        await reranker.rerank("query", ["a"])


@pytest.mark.parametrize("error", [httpx.ReadTimeout("timed out"), httpx.ConnectError("refused")])
async def test_timeouts_and_connection_errors_are_temporary(
    make_reranker: Callable[[Handler], VoyageReranker], error: httpx.TransportError
) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(TemporaryFailureError):
        await make_reranker(fail).rerank("query", ["a"])


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, REJECTED_KEY), (403, REJECTED_KEY), (400, REJECTED_REQUEST), (422, REJECTED_REQUEST)],
)
async def test_client_errors_are_permanent(
    make_reranker: Callable[[Handler], VoyageReranker], status: int, message: str
) -> None:
    reranker = make_reranker(lambda _: httpx.Response(status, json={"detail": "no"}))

    with pytest.raises(PermanentFailureError, match=message):
        await reranker.rerank("query", ["a"])


async def test_the_api_key_query_and_texts_never_reach_errors_or_logs(
    make_reranker: Callable[[Handler], VoyageReranker], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    statuses = iter([401, 429, 400])
    reranker = make_reranker(lambda _: httpx.Response(next(statuses), text=f"echo {API_KEY}"))

    messages = []
    for _ in range(3):
        with pytest.raises((PermanentFailureError, TemporaryFailureError)) as exc_info:
            await reranker.rerank("SECRET QUESTION", ["SECRET CHUNK"])
        messages.append(f"{exc_info.value} {exc_info.value.__cause__!r}")

    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    for text in [*messages, logged]:
        assert API_KEY not in text
        assert "SECRET" not in text
