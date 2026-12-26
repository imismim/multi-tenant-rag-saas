"""`LLMClient` on the Gemini Interactions API (`POST {base_url}/interactions?alt=sse`).

Plain `httpx`, reading server-sent events. The API key is sent in the `x-goog-api-key` header
only; it never appears in errors or logs, and neither do prompts, answers or error bodies.
`store: false` asks Google not to keep the interaction. Sampling parameters are not sent:
Gemini 3.5 and later reject them.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator

import httpx

from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.domain.llm import Completed, LLMEvent, TextDelta

# The event shapes below belong to this revision of the API.
_API_REVISION = "2026-05-20"

_UNAVAILABLE = "The chat model is unavailable"
_REJECTED_KEY = "The chat model service rejected the API key."
_REJECTED_REQUEST = "The chat model service rejected the request"
_BROKEN_OFF = "The chat model's answer broke off."
_FAILED = "The chat model failed to answer."
_MALFORMED = "The chat model service sent an unexpected response."


class GeminiLLMClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        base_url: str,
        model: str,
        thinking_level: str,
        max_output_tokens: int,
        timeout_seconds: float,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/interactions?alt=sse"
        self._model = model
        self._thinking_level = thinking_level
        self._max_output_tokens = max_output_tokens
        self._timeout = timeout_seconds

    async def stream(self, *, system: str, prompt: str) -> AsyncGenerator[LLMEvent]:
        # One deadline for the whole answer. It is applied to each wait for the network, not
        # around the `yield`s, where a timeout would cancel the consumer's code instead.
        deadline = asyncio.get_running_loop().time() + self._timeout
        response = await self._send(system, prompt, deadline)
        try:
            _raise_for_status(response.status_code)
            lines = _lines(response)
            while (line := await _next_line(lines, deadline)) is not None:
                event = _parse(line)
                if event is not None:
                    yield event
                if isinstance(event, Completed):
                    return
            raise TemporaryFailureError(_BROKEN_OFF)
        finally:
            await response.aclose()

    async def _send(self, system: str, prompt: str, deadline: float) -> httpx.Response:
        request = self._client.build_request(
            "POST",
            self._url,
            json={
                "model": self._model,
                "system_instruction": system,
                "input": prompt,
                "stream": True,
                "store": False,
                "generation_config": {
                    "max_output_tokens": self._max_output_tokens,  # thinking counts too
                    "thinking_level": self._thinking_level,
                    "thinking_summaries": "none",
                },
            },
            headers={"x-goog-api-key": self._api_key, "Api-Revision": _API_REVISION},
            timeout=self._timeout,
        )
        try:
            async with asyncio.timeout_at(deadline):
                return await self._client.send(request, stream=True)
        except (httpx.RequestError, TimeoutError) as exc:
            raise TemporaryFailureError(f"{_UNAVAILABLE}.") from exc


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    """Lines ending in a newline only. `aiter_lines` would also split at U+2028 and similar
    characters, which can appear unescaped inside an event's JSON."""
    held = b""
    async for data in response.aiter_bytes():
        *lines, held = (held + data).split(b"\n")
        for line in lines:
            yield line
    yield held


async def _next_line(lines: AsyncIterator[bytes], deadline: float) -> bytes | None:
    """The next line of the response, or None at its end."""
    try:
        async with asyncio.timeout_at(deadline):
            return await anext(lines, None)
    except (httpx.RequestError, TimeoutError) as exc:  # too slow, or the connection dropped
        raise TemporaryFailureError(_BROKEN_OFF) from exc


def _raise_for_status(status: int) -> None:
    if status == 200:
        return
    if status == 429 or status >= 500:
        raise TemporaryFailureError(f"{_UNAVAILABLE} (HTTP {status}).")
    if status in (401, 403):
        raise PermanentFailureError(_REJECTED_KEY)
    raise PermanentFailureError(f"{_REJECTED_REQUEST} (HTTP {status}).")


def _parse(line: bytes) -> LLMEvent | None:
    """The event in one SSE line; None for lines and events that carry no answer text.

    The API sends each event's JSON on a single `data:` line that includes its `event_type`,
    so the other SSE fields are not needed.
    """
    if not line.startswith(b"data:"):
        return None
    data = line.removeprefix(b"data:").strip()
    if data == b"[DONE]":
        return None
    try:
        event = json.loads(data)
        match event["event_type"]:
            case "step.delta" if event["delta"]["type"] == "text":
                text = event["delta"]["text"]
                if not isinstance(text, str):
                    raise PermanentFailureError(_MALFORMED)
                return TextDelta(text)
            case "interaction.completed":
                interaction = event["interaction"]
                return _completed(interaction["status"], interaction.get("usage"))
            case "error":
                if event["error"].get("code") == "service_unavailable":
                    raise TemporaryFailureError(f"{_UNAVAILABLE}.")
                raise PermanentFailureError(_FAILED)
            case _:
                return None
    except (ValueError, KeyError, TypeError, AttributeError):
        # `from None`: the decoding error carries the text it failed on.
        raise PermanentFailureError(_MALFORMED) from None


def _completed(status: object, usage: object) -> Completed:
    if status not in ("completed", "incomplete"):
        raise PermanentFailureError(_FAILED)
    counts = usage if isinstance(usage, dict) else {}
    input_tokens = counts.get("total_input_tokens")
    output_tokens = counts.get("total_output_tokens")
    return Completed(
        truncated=status == "incomplete",
        input_tokens=input_tokens if isinstance(input_tokens, int) else None,
        output_tokens=output_tokens if isinstance(output_tokens, int) else None,
    )
