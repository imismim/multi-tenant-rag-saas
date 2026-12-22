"""GeminiLLMClient against `httpx.MockTransport`. No network.

The SSE bodies follow streams recorded from the Interactions API on 2026-12-22.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing

import httpx
import pytest

from app.adapters.gemini_llm_client import GeminiLLMClient
from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.domain.llm import Completed, LLMEvent, TextDelta

API_KEY = "gemini-test-key-not-real"
BASE_URL = "https://gemini.example.test/v1beta"

Handler = Callable[[httpx.Request], httpx.Response]
MakeClient = Callable[..., GeminiLLMClient]


def sse(*events: dict[str, object]) -> bytes:
    return b"".join(
        f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events
    )


DONE = b"event: done\ndata: [DONE]\n\n"
START = sse(
    {"interaction": {"object": "interaction"}, "event_type": "interaction.created"},
    {"status": "in_progress", "event_type": "interaction.status_update"},
    {"index": 0, "step": {"type": "thought"}, "event_type": "step.start"},
    {
        "index": 0,
        "delta": {"signature": "EsMDCsAD", "type": "thought_signature"},
        "event_type": "step.delta",
    },
    {"index": 0, "event_type": "step.stop"},
    {"index": 1, "step": {"type": "model_output"}, "event_type": "step.start"},
)


def text(value: str) -> bytes:
    return sse({"index": 1, "delta": {"text": value, "type": "text"}, "event_type": "step.delta"})


def completed(status: str = "completed", usage: object = None) -> bytes:
    interaction = {"status": status, "usage": usage, "object": "interaction"}
    return sse({"interaction": interaction, "event_type": "interaction.completed"})


USAGE = {"total_input_tokens": 52, "total_output_tokens": 8, "total_thought_tokens": 53}
ANSWER = START + text("Paris is ") + text("the capital [1].") + completed(usage=USAGE) + DONE


@pytest.fixture
async def make_client() -> AsyncIterator[MakeClient]:
    clients: list[httpx.AsyncClient] = []

    def make(handler: Handler, *, timeout_seconds: float = 5) -> GeminiLLMClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        return GeminiLLMClient(
            client,
            api_key=API_KEY,
            base_url=BASE_URL + "/",
            model="gemini-helium",
            thinking_level="low",
            max_output_tokens=2048,
            timeout_seconds=timeout_seconds,
        )

    yield make
    for client in clients:
        await client.aclose()


def replies(body: bytes) -> Handler:
    return lambda _: httpx.Response(200, content=body)


async def collect(client: GeminiLLMClient) -> list[LLMEvent]:
    return [event async for event in client.stream(system="Rules.", prompt="Question?")]


async def test_request_shape(make_client: MakeClient) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=ANSWER)

    await collect(make_client(handler))

    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/interactions?alt=sse"
    assert request.headers["x-goog-api-key"] == API_KEY
    assert request.headers["Api-Revision"] == "2026-05-20"
    assert json.loads(request.content) == {
        "model": "gemini-helium",
        "system_instruction": "Rules.",
        "input": "Question?",
        "stream": True,
        "store": False,
        "generation_config": {
            "max_output_tokens": 2048,
            "thinking_level": "low",
            "thinking_summaries": "none",
        },
    }


async def test_text_is_streamed_without_the_thinking(make_client: MakeClient) -> None:
    assert await collect(make_client(replies(ANSWER))) == [
        TextDelta("Paris is "),
        TextDelta("the capital [1]."),
        Completed(truncated=False, input_tokens=52, output_tokens=8),
    ]


async def test_an_incomplete_interaction_is_truncated(make_client: MakeClient) -> None:
    body = START + text("Par") + completed("incomplete", USAGE)

    assert (await collect(make_client(replies(body))))[-1] == Completed(True, 52, 8)


@pytest.mark.parametrize("usage", [None, {}, {"total_input_tokens": "many"}])
async def test_missing_usage_is_unknown_not_an_error(
    make_client: MakeClient, usage: object
) -> None:
    body = text("Hi") + completed(usage=usage)

    assert (await collect(make_client(replies(body))))[-1] == Completed(False, None, None)


def raw_text(value: str) -> bytes:
    """A text event with non-ASCII characters unescaped and CRLF line ends."""
    event = {"delta": {"text": value, "type": "text"}, "event_type": "step.delta"}
    return f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\n".encode()


async def test_text_split_anywhere_between_network_chunks(make_client: MakeClient) -> None:
    body = raw_text("Привіт, світ") + completed()

    async def drip() -> AsyncIterator[bytes]:
        for i in range(len(body)):
            yield body[i : i + 1]

    events = await collect(make_client(lambda _: httpx.Response(200, content=drip())))

    assert events[0] == TextDelta("Привіт, світ")


async def test_unicode_line_separators_do_not_split_an_event(make_client: MakeClient) -> None:
    """They are common in PDF text and may appear unescaped in JSON."""
    value = "one\u2028two\u0085three"

    events = await collect(make_client(replies(raw_text(value) + completed())))

    assert events[0] == TextDelta(value)


@pytest.mark.parametrize("body", [b"", START, START + text("Par"), START + text("Par") + DONE])
async def test_a_stream_that_ends_early_is_temporary(make_client: MakeClient, body: bytes) -> None:
    with pytest.raises(TemporaryFailureError):
        await collect(make_client(replies(body)))


@pytest.mark.parametrize(
    "status", ["failed", "cancelled", "requires_action", "requires_continuation"]
)
async def test_an_interaction_that_did_not_complete_is_permanent(
    make_client: MakeClient, status: str
) -> None:
    with pytest.raises(PermanentFailureError):
        await collect(make_client(replies(START + completed(status))))


@pytest.mark.parametrize(
    ("code", "expected"),
    [("service_unavailable", TemporaryFailureError), ("not_found", PermanentFailureError)],
)
async def test_an_error_event_fails_the_stream_after_its_text(
    make_client: MakeClient, code: str, expected: type[Exception]
) -> None:
    error = {"error": {"code": code, "message": "details"}, "event_type": "error"}
    client = make_client(replies(START + text("Par") + sse(error)))

    received = []
    with pytest.raises(expected) as exc_info:
        async for event in client.stream(system="s", prompt="p"):
            received.append(event)

    assert received == [TextDelta("Par")]
    assert "details" not in str(exc_info.value)


@pytest.mark.parametrize(
    "body",
    [
        b"data: {not json\n\n",
        b"data: 42\n\n",
        b'data: {"event_type":"step.delta"}\n\n',
        b'data: {"event_type":"step.delta","delta":{"type":"text"}}\n\n',
        b'data: {"event_type":"step.delta","delta":{"type":"text","text":7}}\n\n',
        b'data: {"event_type":"interaction.completed"}\n\n',
    ],
)
async def test_malformed_events_are_permanent(make_client: MakeClient, body: bytes) -> None:
    with pytest.raises(PermanentFailureError):
        await collect(make_client(replies(body)))


@pytest.mark.parametrize(
    ("status", "expected", "message"),
    [
        (429, TemporaryFailureError, "unavailable .HTTP 429"),
        (500, TemporaryFailureError, "unavailable .HTTP 500"),
        (503, TemporaryFailureError, "unavailable .HTTP 503"),
        (401, PermanentFailureError, "rejected the API key"),
        (403, PermanentFailureError, "rejected the API key"),
        (400, PermanentFailureError, "rejected the request .HTTP 400"),
        (404, PermanentFailureError, "rejected the request .HTTP 404"),
    ],
)
async def test_http_errors(
    make_client: MakeClient, status: int, expected: type[Exception], message: str
) -> None:
    body = {"error": {"message": "details", "code": "x"}}
    client = make_client(lambda _: httpx.Response(status, json=body))

    with pytest.raises(expected, match=message):
        await collect(client)


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
async def test_timeouts_and_connection_errors_are_temporary(
    make_client: MakeClient, error: httpx.TransportError
) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(TemporaryFailureError):
        await collect(make_client(fail))


class SlowBody(httpx.AsyncByteStream):
    """One text event, then a trickle of events that never completes."""

    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield text("Par")
        while True:
            await asyncio.sleep(0.01)
            yield b": keep-alive\n\n"

    async def aclose(self) -> None:
        self.closed = True


async def test_the_timeout_covers_the_whole_stream(make_client: MakeClient) -> None:
    """Data keeps arriving, so a per-read timeout would never fire."""
    body = SlowBody()
    client = make_client(lambda _: httpx.Response(200, stream=body), timeout_seconds=0.1)

    async with asyncio.timeout(5):
        with pytest.raises(TemporaryFailureError):
            await collect(client)

    assert body.closed


async def test_closing_the_stream_closes_the_request(make_client: MakeClient) -> None:
    body = SlowBody()
    client = make_client(lambda _: httpx.Response(200, stream=body))

    async with aclosing(client.stream(system="s", prompt="p")) as events:
        assert await anext(events) == TextDelta("Par")

    assert body.closed


async def test_the_api_key_and_texts_never_reach_errors_or_logs(
    make_client: MakeClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    secret = f"echo {API_KEY} SECRET"
    error = {"error": {"code": "SECRET", "message": secret}, "event_type": "error"}
    responses = iter(
        [
            httpx.Response(401, text=secret),
            httpx.Response(429, text=secret),
            httpx.Response(400, text=secret),
            httpx.Response(200, content=sse(error)),
            httpx.Response(200, content=f"data: {secret}\n\n".encode()),
            httpx.Response(200, content=text("SECRET ANSWER")),
        ]
    )
    client = make_client(lambda _: next(responses))

    messages = []
    for _ in range(6):
        with pytest.raises((PermanentFailureError, TemporaryFailureError)) as exc_info:
            async for _event in client.stream(system="SECRET RULES", prompt="SECRET QUESTION"):
                pass
        messages.append(f"{exc_info.value} {exc_info.value.__cause__!r}")

    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    for output in [*messages, logged]:
        assert API_KEY not in output
        assert "SECRET" not in output
