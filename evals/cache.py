"""Recorded API responses, so that repeat runs need no API key and give the same numbers.

`CachedEmbedder` and `CachedReranker` wrap the ports. Keys hash everything the response
depends on, so a changed model, setting or text misses the cache.
"""

import asyncio
import base64
import hashlib
import json
import struct
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path

from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.domain.ports import Embedder, Reranker

# Waits between attempts; together longer than a one-minute rate limit window.
RETRY_DELAYS_SECONDS = (2.0, 10.0, 30.0, 60.0)


class EvalError(Exception):
    """The run cannot continue.

    Deliberately not a domain error: `SearchService` handles those by falling back to the
    order before reranking, which would silently record wrong numbers.
    """


class ResponseCache:
    """A JSON Lines file of `{"k": key, "v": value}`, appended to as responses arrive."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._values: dict[str, str | float] = {}
        self._used: set[str] = set()
        if path.exists():
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    entry = json.loads(line)
                    self._values[entry["k"]] = entry["v"]

    def get(self, key: str) -> str | float | None:
        self._used.add(key)
        return self._values.get(key)

    def add(self, entries: Mapping[str, str | float]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(_lines(entries))
        self._values.update(entries)

    def prune(self) -> int:
        """Remove the entries nobody asked for since loading; return how many."""
        kept = {key: value for key, value in self._values.items() if key in self._used}
        removed = len(self._values) - len(kept)
        if removed:
            self._path.write_text(_lines(kept), encoding="utf-8")
            self._values = kept
        return removed


class CachedEmbedder:
    """`inner` is None without an API key; then a miss is an `EvalError`."""

    def __init__(
        self,
        cache: ResponseCache,
        inner: Embedder | None,
        *,
        model: str,
        dimension: int,
        retry_delays: Sequence[float] = RETRY_DELAYS_SECONDS,
    ) -> None:
        self._cache = cache
        self._inner = inner
        self._model = model
        self._dimension = dimension
        self._retry_delays = retry_delays

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        keys = {text: self._key("document", text) for text in texts}
        missing = [text for text, key in keys.items() if self._cache.get(key) is None]
        if missing:
            inner = _available(self._inner)
            vectors = await _with_retries(
                lambda: inner.embed_documents(missing), self._retry_delays
            )
            self._cache.add(
                {keys[text]: _packed(v) for text, v in zip(missing, vectors, strict=True)}
            )
        return [self._vector(keys[text]) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        key = self._key("query", text)
        if self._cache.get(key) is None:
            inner = _available(self._inner)
            vector = await _with_retries(lambda: inner.embed_query(text), self._retry_delays)
            self._cache.add({key: _packed(vector)})
        return self._vector(key)

    def _key(self, input_type: str, text: str) -> str:
        return _hash("embedding", self._model, str(self._dimension), input_type, text)

    def _vector(self, key: str) -> list[float]:
        data = base64.b64decode(str(self._cache.get(key)))
        return list(struct.unpack(f"<{self._dimension}f", data))


class CachedReranker:
    """Scores are cached per text. The other texts in a request move a score only slightly
    (at most 0.004 when 40 texts were split in two), too little to matter here.

    `inner` is None without an API key; then a miss is an `EvalError`.
    """

    def __init__(
        self,
        cache: ResponseCache,
        inner: Reranker | None,
        *,
        model: str,
        retry_delays: Sequence[float] = RETRY_DELAYS_SECONDS,
    ) -> None:
        self._cache = cache
        self._inner = inner
        self._model = model
        self._retry_delays = retry_delays

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        keys = {text: _hash("rerank", self._model, query, text) for text in texts}
        missing = [text for text, key in keys.items() if self._cache.get(key) is None]
        if missing:
            inner = _available(self._inner)
            scores = await _with_retries(lambda: inner.rerank(query, missing), self._retry_delays)
            self._cache.add(
                {keys[text]: score for text, score in zip(missing, scores, strict=True)}
            )
        return [float(self._cache.get(keys[text]) or 0.0) for text in texts]


def _available[T](inner: T | None) -> T:
    if inner is None:
        raise EvalError("A response is not in the cache and VOYAGE_API_KEY is not set.")
    return inner


async def _with_retries[T](call: Callable[[], Awaitable[T]], delays: Sequence[float]) -> T:
    for delay in (*delays, None):
        try:
            return await call()
        except PermanentFailureError as exc:
            raise EvalError(exc.message) from exc
        except TemporaryFailureError as exc:
            if delay is None:
                raise EvalError(f"{exc.message} Run again to continue.") from exc
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")


def _hash(*parts: str) -> str:
    """32 hex digits are plenty for a few thousand entries."""
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


def _packed(vector: Sequence[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def _lines(entries: Mapping[str, str | float]) -> str:
    return "".join(json.dumps({"k": key, "v": value}) + "\n" for key, value in entries.items())
