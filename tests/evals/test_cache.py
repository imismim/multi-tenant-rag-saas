import struct
from pathlib import Path

import pytest

from app.domain.errors import PermanentFailureError, TemporaryFailureError
from evals.cache import CachedEmbedder, CachedReranker, EvalError, ResponseCache
from tests.fakes import FakeEmbedder, FakeReranker


def embedder(path: Path, inner: FakeEmbedder | None, *, model: str = "m") -> CachedEmbedder:
    return CachedEmbedder(ResponseCache(path), inner, model=model, dimension=4, retry_delays=(0, 0))


def reranker(path: Path, inner: FakeReranker | None, *, model: str = "m") -> CachedReranker:
    return CachedReranker(ResponseCache(path), inner, model=model, retry_delays=(0, 0))


async def test_embeddings_are_recorded_and_replayed_without_a_key(tmp_path: Path) -> None:
    path, inner = tmp_path / "cache" / "e.jsonl", FakeEmbedder()
    inner.query_vector = [0.1, 0.2, 0.3, 0.4]
    recorded = embedder(path, inner)
    documents = await recorded.embed_documents(["a", "bb"])
    query = await recorded.embed_query("a")

    replayed = embedder(path, None)

    assert await replayed.embed_documents(["bb", "a"]) == [documents[1], documents[0]]
    assert await replayed.embed_query("a") == query
    # The first run already sees the stored 32-bit values, so both runs rank alike.
    assert query == list(struct.unpack("<4f", struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)))


async def test_only_missing_texts_are_requested(tmp_path: Path) -> None:
    inner = FakeEmbedder()
    cached = embedder(tmp_path / "e.jsonl", inner)
    await cached.embed_documents(["a"])
    await cached.embed_documents(["a", "b", "b"])

    assert inner.calls == [["a"], ["b"]]


async def test_a_changed_model_or_input_type_misses_the_cache(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    await embedder(path, FakeEmbedder()).embed_documents(["a"])

    with pytest.raises(EvalError, match="VOYAGE_API_KEY"):
        await embedder(path, None).embed_query("a")
    with pytest.raises(EvalError, match="VOYAGE_API_KEY"):
        await embedder(path, None, model="other").embed_documents(["a"])


async def test_rerank_scores_are_cached_per_text(tmp_path: Path) -> None:
    path, inner = tmp_path / "r.jsonl", FakeReranker()
    inner.scores = {"a": 0.1, "b": 0.9}
    await reranker(path, inner).rerank("q", ["a", "b"])

    assert await reranker(path, None).rerank("q", ["b", "a"]) == [0.9, 0.1]
    with pytest.raises(EvalError, match="VOYAGE_API_KEY"):
        await reranker(path, None).rerank("another question", ["a"])


async def test_temporary_failures_are_retried_and_then_stop_the_run(tmp_path: Path) -> None:
    class Flaky(FakeReranker):
        failures = 2

        async def rerank(self, query: str, texts: object) -> list[float]:
            if self.failures:
                self.failures -= 1
                raise TemporaryFailureError("busy")
            return [0.5]

    assert await reranker(tmp_path / "r.jsonl", Flaky()).rerank("q", ["a"]) == [0.5]

    # Not a domain error: `SearchService` would swallow one and fall back to the fused order.
    down = FakeReranker()
    for error in (TemporaryFailureError("busy"), PermanentFailureError("rejected")):
        down.calls.clear()
        down.fail_with = error
        with pytest.raises(EvalError, match=error.message):
            await reranker(tmp_path / "r.jsonl", down).rerank("q", ["b"])
        assert len(down.calls) == (3 if isinstance(error, TemporaryFailureError) else 1)


async def test_an_interrupted_run_keeps_what_was_answered(tmp_path: Path) -> None:
    path, inner = tmp_path / "e.jsonl", FakeEmbedder()
    first = embedder(path, inner)
    await first.embed_documents(["a"])
    inner.fail_with = PermanentFailureError("down")
    with pytest.raises(EvalError):
        await first.embed_documents(["b"])

    again = FakeEmbedder()
    await embedder(path, again).embed_documents(["a", "b"])
    assert again.calls == [["b"]]


async def test_prune_drops_entries_this_run_did_not_use(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    await embedder(path, FakeEmbedder()).embed_documents(["a", "b"])

    cache = ResponseCache(path)
    await CachedEmbedder(cache, None, model="m", dimension=4).embed_documents(["b"])
    assert cache.prune() == 1

    await embedder(path, None).embed_documents(["b"])
    with pytest.raises(EvalError):
        await embedder(path, None).embed_documents(["a"])
