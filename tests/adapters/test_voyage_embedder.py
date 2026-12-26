"""VoyageEmbedder against `httpx.MockTransport`. No network."""

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from app.adapters.voyage_embedder import VoyageEmbedder
from app.domain.errors import PermanentFailureError, TemporaryFailureError

API_KEY = "pa-test-key-not-real"
BASE_URL = "https://embeddings.example.test/v1"
DIMENSION = 4
REJECTED_KEY = "The embedding service rejected the API key."
REJECTED_REQUEST = "The embedding service rejected the request."

Handler = Callable[[httpx.Request], httpx.Response]


def vector(i: int) -> list[float]:
    return [float(i)] * DIMENSION


def embeddings_response(request: httpx.Request, *, reverse: bool = False) -> httpx.Response:
    """A Voyage-shaped success: one vector per input, filled with the input's batch index."""
    count = len(json.loads(request.content)["input"])
    data = [{"object": "embedding", "embedding": vector(i), "index": i} for i in range(count)]
    if reverse:
        data.reverse()
    return httpx.Response(200, json={"object": "list", "data": data, "model": "voyage-4"})


class Recorder:
    def __init__(self, handler: Handler) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)

    def bodies(self) -> list[dict[str, Any]]:  # Any: decoded JSON
        return [json.loads(request.content) for request in self.requests]


@pytest.fixture
async def make_embedder() -> AsyncIterator[Callable[..., VoyageEmbedder]]:
    clients: list[httpx.AsyncClient] = []

    def make(handler: Handler, *, batch_size: int = 128) -> VoyageEmbedder:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        return VoyageEmbedder(
            client,
            api_key=API_KEY,
            base_url=BASE_URL + "/",  # a trailing slash must not double up
            model="voyage-4",
            dimension=DIMENSION,
            batch_size=batch_size,
            timeout_seconds=7,
        )

    yield make
    for client in clients:
        await client.aclose()


async def test_request_shape_and_auth_header(make_embedder: Callable[..., VoyageEmbedder]) -> None:
    recorder = Recorder(embeddings_response)

    vectors = await make_embedder(recorder).embed_documents(["first text", "second text"])

    assert vectors == [vector(0), vector(1)]
    [request] = recorder.requests
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/embeddings"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.headers["Content-Type"] == "application/json"
    assert request.extensions["timeout"]["read"] == 7
    assert recorder.bodies() == [
        {
            "input": ["first text", "second text"],
            "model": "voyage-4",
            "input_type": "document",
            "output_dimension": DIMENSION,
        }
    ]


async def test_texts_are_sent_in_batches_and_vectors_keep_the_input_order(
    make_embedder: Callable[..., VoyageEmbedder],
) -> None:
    recorder = Recorder(embeddings_response)
    texts = [f"text {i}" for i in range(5)]

    vectors = await make_embedder(recorder, batch_size=2).embed_documents(texts)

    assert [body["input"] for body in recorder.bodies()] == [texts[0:2], texts[2:4], texts[4:5]]
    assert vectors == [vector(0), vector(1), vector(0), vector(1), vector(0)]


async def test_vectors_are_ordered_by_their_index(
    make_embedder: Callable[..., VoyageEmbedder],
) -> None:
    embedder = make_embedder(lambda request: embeddings_response(request, reverse=True))

    assert await embedder.embed_documents(["a", "b", "c"]) == [vector(0), vector(1), vector(2)]


async def test_no_texts_means_no_request(make_embedder: Callable[..., VoyageEmbedder]) -> None:
    recorder = Recorder(embeddings_response)

    assert await make_embedder(recorder).embed_documents([]) == []
    assert recorder.requests == []


@pytest.mark.parametrize(
    "data",
    [
        [{"embedding": [1.0] * (DIMENSION + 1), "index": 0}],  # wrong dimension
        [{"embedding": [1.0] * (DIMENSION - 1), "index": 0}],
        [],  # too few vectors
        [{"embedding": vector(0), "index": 0}, {"embedding": vector(1), "index": 1}],  # too many
        [{"embedding": vector(0), "index": 5}],  # unknown index
        [{"embedding": "not a vector", "index": 0}],
    ],
)
async def test_a_response_that_does_not_match_the_request_is_permanent(
    make_embedder: Callable[..., VoyageEmbedder], data: list[dict[str, Any]]
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(200, json={"data": data}))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await embedder.embed_documents(["only one"])


async def test_a_body_that_is_not_json_is_permanent(
    make_embedder: Callable[..., VoyageEmbedder],
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(200, text="<html>"))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await embedder.embed_documents(["text"])


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_rate_limits_and_server_errors_are_temporary(
    make_embedder: Callable[..., VoyageEmbedder], status: int
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(status, json={"detail": "busy"}))

    with pytest.raises(TemporaryFailureError):
        await embedder.embed_documents(["text"])


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timed out"),
        httpx.ConnectTimeout("timed out"),
        httpx.ConnectError("refused"),
        httpx.RemoteProtocolError("server hung up"),
    ],
)
async def test_timeouts_and_connection_errors_are_temporary(
    make_embedder: Callable[..., VoyageEmbedder], error: httpx.TransportError
) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(TemporaryFailureError):
        await make_embedder(fail).embed_documents(["text"])


@pytest.mark.parametrize("status", [401, 403])
async def test_a_rejected_api_key_is_permanent(
    make_embedder: Callable[..., VoyageEmbedder], status: int
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(status, json={"detail": "bad key"}))

    with pytest.raises(PermanentFailureError, match=REJECTED_KEY):
        await embedder.embed_documents(["text"])


@pytest.mark.parametrize("status", [400, 404, 413, 422])
async def test_other_client_errors_are_permanent(
    make_embedder: Callable[..., VoyageEmbedder], status: int
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(status, json={"detail": "bad input"}))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await embedder.embed_documents(["text"])


async def test_the_api_key_and_texts_never_reach_errors_or_logs(
    make_embedder: Callable[..., VoyageEmbedder], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    statuses = iter([401, 429, 400])
    embedder = make_embedder(lambda _: httpx.Response(next(statuses), text=f"echo {API_KEY}"))

    messages = []
    for _ in range(3):
        with pytest.raises((PermanentFailureError, TemporaryFailureError)) as exc_info:
            await embedder.embed_documents(["SECRET DOCUMENT TEXT"])
        messages.append(f"{exc_info.value} {exc_info.value.__cause__!r}")

    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    for text in [*messages, logged]:
        assert API_KEY not in text
        assert "SECRET DOCUMENT TEXT" not in text


# --- Queries ---


async def test_a_query_is_embedded_alone_with_the_query_input_type(
    make_embedder: Callable[..., VoyageEmbedder],
) -> None:
    recorder = Recorder(embeddings_response)

    assert await make_embedder(recorder).embed_query("What is hybrid search?") == vector(0)
    [request] = recorder.requests
    assert str(request.url) == f"{BASE_URL}/embeddings"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert recorder.bodies() == [
        {
            "input": ["What is hybrid search?"],
            "model": "voyage-4",
            "input_type": "query",
            "output_dimension": DIMENSION,
        }
    ]


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, TemporaryFailureError), (503, TemporaryFailureError), (401, PermanentFailureError)],
)
async def test_query_errors_are_classified_like_document_errors(
    make_embedder: Callable[..., VoyageEmbedder], status: int, error: type[Exception]
) -> None:
    embedder = make_embedder(lambda _: httpx.Response(status, json={"detail": "no"}))

    with pytest.raises(error):
        await embedder.embed_query("question")


async def test_a_query_vector_of_the_wrong_dimension_is_permanent(
    make_embedder: Callable[..., VoyageEmbedder],
) -> None:
    data = [{"embedding": [1.0] * (DIMENSION + 1), "index": 0}]
    embedder = make_embedder(lambda _: httpx.Response(200, json={"data": data}))

    with pytest.raises(PermanentFailureError, match=REJECTED_REQUEST):
        await embedder.embed_query("question")
