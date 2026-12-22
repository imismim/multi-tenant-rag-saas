import logging
import uuid
from datetime import UTC, datetime
from typing import cast

import pytest

from app.domain.entities import ChunkHit, Membership, WorkspaceRole
from app.domain.errors import (
    InvalidInputError,
    PermanentFailureError,
    ServiceUnavailableError,
    TemporaryFailureError,
)
from app.repositories.chunks import ChunkRepository
from app.services.search import SearchLimits, SearchService
from tests.fakes import FakeChunkRepository, FakeEmbedder, FakeReranker

LIMITS = SearchLimits(
    candidates_per_retriever=40,
    rrf_k=60,
    default_top_k=3,
    max_top_k=5,
    max_query_chars=20,
    hnsw_ef_search=100,
)
DOCUMENT = uuid.uuid4()


def member() -> Membership:
    return Membership(
        workspace_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        role=WorkspaceRole.MEMBER,
        created_at=datetime.now(UTC),
    )


def hit(name: str, score: float = 0.5) -> ChunkHit:
    """A hit whose text is `name`; the same name always has the same chunk id."""
    return ChunkHit(
        chunk_id=uuid.uuid5(DOCUMENT, name),
        document_id=DOCUMENT,
        filename="report.pdf",
        ordinal=len(name),
        page=2,
        text=name,
        score=score,
    )


@pytest.fixture
def actor() -> Membership:
    return member()


@pytest.fixture
def chunks() -> FakeChunkRepository:
    return FakeChunkRepository()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def reranker() -> FakeReranker:
    return FakeReranker()


def make_service(
    chunks: FakeChunkRepository,
    embedder: FakeEmbedder,
    reranker: FakeReranker | None,
    limits: SearchLimits = LIMITS,
) -> SearchService:
    return SearchService(
        chunks=cast(ChunkRepository, chunks),  # mirrors the repository's interface
        embedder=embedder,
        reranker=reranker,
        limits=limits,
    )


@pytest.fixture
def service(
    chunks: FakeChunkRepository, embedder: FakeEmbedder, reranker: FakeReranker
) -> SearchService:
    return make_service(chunks, embedder, reranker)


@pytest.fixture
def plain(chunks: FakeChunkRepository, embedder: FakeEmbedder) -> SearchService:
    """Reranking disabled."""
    return make_service(chunks, embedder, None)


# --- Validation ---


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
async def test_an_empty_query_is_rejected_before_any_work(
    service: SearchService, actor: Membership, embedder: FakeEmbedder, query: str
) -> None:
    with pytest.raises(InvalidInputError, match="query"):
        await service.search(actor, query)

    assert embedder.queries == []


async def test_the_query_length_limit_counts_characters_after_stripping(
    service: SearchService, actor: Membership, embedder: FakeEmbedder
) -> None:
    await service.search(actor, "  " + "я" * 20 + "  ")  # exactly the limit
    with pytest.raises(InvalidInputError, match="20 characters"):
        await service.search(actor, "я" * 21)

    assert embedder.queries == ["я" * 20]


@pytest.mark.parametrize("top_k", [0, -1, 6])
async def test_top_k_out_of_range_is_rejected(
    service: SearchService, actor: Membership, top_k: int
) -> None:
    with pytest.raises(InvalidInputError, match="top_k"):
        await service.search(actor, "question", top_k=top_k)


# --- Retrieval and fusion ---


async def test_both_retrievers_search_the_actors_workspace_with_the_stripped_query(
    plain: SearchService, actor: Membership, chunks: FakeChunkRepository, embedder: FakeEmbedder
) -> None:
    embedder.query_vector = [0.1, 0.2, 0.3, 0.4]

    await plain.search(actor, "  hybrid search  ")

    assert embedder.queries == ["hybrid search"]
    assert chunks.searches == [
        ("vector", actor.workspace_id, [0.1, 0.2, 0.3, 0.4], 40),
        ("text", actor.workspace_id, "hybrid search", 40),
    ]
    assert chunks.ef_searches == [100]


async def test_results_are_fused_by_reciprocal_rank(
    plain: SearchService, actor: Membership, chunks: FakeChunkRepository
) -> None:
    chunks.vector_hits[actor.workspace_id] = [hit("a", 0.9), hit("both", 0.8), hit("c", 0.7)]
    chunks.text_hits[actor.workspace_id] = [hit("both", 3.0), hit("d", 2.0)]

    result = await plain.search(actor, "question", top_k=5)

    assert [r.chunk.text for r in result.results] == ["both", "a", "d", "c"]
    first = result.results[0]
    assert first.rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert (first.rank, first.score, first.rerank_score) == (1, first.rrf_score, None)
    assert result.reranked is False
    assert [r.rank for r in result.results] == [1, 2, 3, 4]


async def test_the_sources_come_with_each_result(
    plain: SearchService, actor: Membership, chunks: FakeChunkRepository
) -> None:
    chunks.text_hits[actor.workspace_id] = [hit("only")]

    [result] = (await plain.search(actor, "question")).results

    assert result.chunk == hit("only")


async def test_top_k_defaults_and_limits_the_results(
    plain: SearchService, actor: Membership, chunks: FakeChunkRepository
) -> None:
    chunks.vector_hits[actor.workspace_id] = [hit(name) for name in "abcdefg"]

    assert len((await plain.search(actor, "question")).results) == 3
    assert len((await plain.search(actor, "question", top_k=5)).results) == 5


async def test_an_empty_workspace_has_no_results_and_is_not_reranked(
    service: SearchService, actor: Membership, reranker: FakeReranker
) -> None:
    result = await service.search(actor, "question")

    assert result.results == []
    assert result.reranked is False
    assert reranker.calls == []


# --- Reranking ---


async def test_the_reranker_orders_every_fused_candidate(
    service: SearchService, actor: Membership, chunks: FakeChunkRepository, reranker: FakeReranker
) -> None:
    chunks.vector_hits[actor.workspace_id] = [hit("a"), hit("b"), hit("c"), hit("d")]
    reranker.scores = {"a": 0.1, "b": 0.2, "c": 0.9, "d": 0.4}

    result = await service.search(actor, " question ", top_k=2)

    assert reranker.calls == [("question", ["a", "b", "c", "d"])]  # all, before top_k
    assert result.reranked is True
    assert [(r.chunk.text, r.score, r.rerank_score) for r in result.results] == [
        ("c", 0.9, 0.9),
        ("d", 0.4, 0.4),
    ]
    assert result.results[0].rrf_score == pytest.approx(1 / 63)


async def test_equal_rerank_scores_keep_the_fused_order(
    service: SearchService, actor: Membership, chunks: FakeChunkRepository, reranker: FakeReranker
) -> None:
    chunks.vector_hits[actor.workspace_id] = [hit("a"), hit("b"), hit("c")]
    reranker.scores = {"a": 0.5, "b": 0.5, "c": 0.5}

    result = await service.search(actor, "question")

    assert [r.chunk.text for r in result.results] == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("error", "level"),
    [
        (TemporaryFailureError("The reranking service is unavailable."), logging.WARNING),
        (PermanentFailureError("The reranking service rejected the API key."), logging.ERROR),
    ],
)
async def test_a_reranker_failure_falls_back_to_the_fused_order(
    service: SearchService,
    actor: Membership,
    chunks: FakeChunkRepository,
    reranker: FakeReranker,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    level: int,
) -> None:
    caplog.set_level(logging.INFO)
    chunks.vector_hits[actor.workspace_id] = [hit("a"), hit("b")]
    reranker.fail_with = error

    result = await service.search(actor, "question")

    assert result.reranked is False
    assert [(r.chunk.text, r.rerank_score) for r in result.results] == [("a", None), ("b", None)]
    assert result.results[0].score == result.results[0].rrf_score
    [failure] = [r for r in caplog.records if r.getMessage() == "reranking failed"]
    assert failure.levelno == level
    assert vars(failure)["error_type"] == type(error).__name__


async def test_an_unexpected_reranker_error_is_not_hidden(
    service: SearchService, actor: Membership, chunks: FakeChunkRepository, reranker: FakeReranker
) -> None:
    chunks.vector_hits[actor.workspace_id] = [hit("a")]
    reranker.fail_with = RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        await service.search(actor, "question")


# --- Embedding failures ---


@pytest.mark.parametrize(
    "error",
    [
        TemporaryFailureError("The embedding service is unavailable."),
        PermanentFailureError("The embedding service rejected the API key."),
    ],
)
async def test_an_embedding_failure_makes_search_unavailable(
    service: SearchService,
    actor: Membership,
    chunks: FakeChunkRepository,
    embedder: FakeEmbedder,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    embedder.fail_with = error

    with pytest.raises(ServiceUnavailableError) as exc_info:
        await service.search(actor, "question")

    assert exc_info.value.code == "search_unavailable"
    assert exc_info.value.message == "Search is temporarily unavailable."
    assert chunks.searches == []
    [failure] = [r for r in caplog.records if r.getMessage() == "query embedding failed"]
    assert vars(failure)["error_type"] == type(error).__name__


# --- Logging ---


async def test_a_search_is_logged_without_the_query_chunks_or_filenames(
    service: SearchService,
    actor: Membership,
    chunks: FakeChunkRepository,
    reranker: FakeReranker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    chunks.vector_hits[actor.workspace_id] = [hit("SECRET CHUNK A"), hit("SECRET CHUNK B")]
    chunks.text_hits[actor.workspace_id] = [hit("SECRET CHUNK B")]

    await service.search(actor, "SECRET QUESTION", top_k=1)

    [record] = [r for r in caplog.records if r.getMessage() == "search"]
    fields = vars(record)
    assert fields["workspace_id"] == str(actor.workspace_id)
    assert (fields["top_k"], fields["vector_candidates"], fields["text_candidates"]) == (1, 2, 1)
    assert (fields["results"], fields["reranked"]) == (1, True)
    assert isinstance(fields["duration_ms"], int | float)
    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "SECRET" not in logged
    assert "report.pdf" not in logged
