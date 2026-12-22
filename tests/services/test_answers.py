import logging
import uuid
from datetime import UTC, datetime
from typing import cast

import pytest

from app.domain.entities import ChunkHit, Membership, WorkspaceRole
from app.domain.errors import (
    InvalidInputError,
    PermanentFailureError,
    TemporaryFailureError,
)
from app.domain.prompting import SYSTEM_INSTRUCTION
from app.services.answers import (
    AnswerDelta,
    AnswerDone,
    AnswerEvent,
    AnswerFailed,
    AnswerLimits,
    AnswerService,
    AnswerSources,
    Source,
)
from app.services.search import RankedChunk, SearchResult, SearchService
from tests.fakes import FakeLLMClient

NOT_FOUND = "I couldn't find the answer in this workspace's documents."
LIMITS = AnswerLimits(context_chunks=3, max_context_chars=1000, min_rerank_score=0.4)


def hit(text: str) -> ChunkHit:
    return ChunkHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="report.pdf",
        ordinal=0,
        page=2,
        text=text,
        score=0.5,
    )


class FakeSearch:
    """Returns chunks with the given rerank scores (None: not reranked)."""

    def __init__(self) -> None:
        self.chunks = [hit("First source."), hit("Second source.")]
        self.rerank_scores: list[float] | None = [0.9, 0.2]
        self.calls: list[tuple[Membership, str, int | None]] = []
        self.fail_with: Exception | None = None

    async def search(self, actor: Membership, query: str, top_k: int | None = None) -> SearchResult:
        self.calls.append((actor, query, top_k))
        if self.fail_with is not None:
            raise self.fail_with
        scores = self.rerank_scores or [None] * len(self.chunks)
        results = [
            RankedChunk(rank=i, score=0.5, rrf_score=0.01, rerank_score=score, chunk=chunk)
            for i, (chunk, score) in enumerate(zip(self.chunks, scores, strict=True), start=1)
        ]
        return SearchResult(
            query=query.strip(), reranked=self.rerank_scores is not None, results=results
        )


@pytest.fixture
def actor() -> Membership:
    return Membership(
        workspace_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        role=WorkspaceRole.MEMBER,
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def search() -> FakeSearch:
    return FakeSearch()


@pytest.fixture
def llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def service(search: FakeSearch, llm: FakeLLMClient) -> AnswerService:
    return AnswerService(search=cast(SearchService, search), llm=llm, limits=LIMITS)


async def ask(
    service: AnswerService, actor: Membership, question: str = "Why?"
) -> list[AnswerEvent]:
    return [event async for event in await service.answer(actor, question)]


async def test_an_answer_streams_with_its_sources_and_citations(
    service: AnswerService, actor: Membership, search: FakeSearch, llm: FakeLLMClient
) -> None:
    llm.deltas = ["Because ", "of this [", "2] and that [1", "][2][7]."]

    events = await ask(service, actor, "  Why?  ")

    first, second = Source(1, search.chunks[0]), Source(2, search.chunks[1])
    assert events == [
        AnswerSources([first, second]),
        AnswerDelta("Because "),
        AnswerDelta("of this "),
        AnswerDelta("[2] and that "),
        AnswerDelta("[1][2]."),
        AnswerDone(
            answer="Because of this [2] and that [1][2].",
            citations=[second, first],
            insufficient_context=False,
            truncated=False,
            reranked=True,
        ),
    ]
    assert search.calls == [(actor, "  Why?  ", 3)]
    [(system, prompt)] = llm.calls
    assert system == SYSTEM_INSTRUCTION
    assert "[1] report.pdf, page 2\nFirst source." in prompt
    assert "<question>\nWhy?\n</question>" in prompt


async def test_only_chunks_that_fit_are_sources(
    actor: Membership, search: FakeSearch, llm: FakeLLMClient
) -> None:
    limits = AnswerLimits(context_chunks=3, max_context_chars=40, min_rerank_score=0.4)
    service = AnswerService(search=cast(SearchService, search), llm=llm, limits=limits)
    llm.deltas = ["A [1]. B [2]."]

    events = await ask(service, actor)

    assert events[0] == AnswerSources([Source(1, search.chunks[0])])
    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert (done.answer, done.citations) == ("A [1]. B .", [Source(1, search.chunks[0])])


async def test_a_truncated_answer_says_so(
    service: AnswerService, actor: Membership, llm: FakeLLMClient
) -> None:
    llm.truncated = True

    done = (await ask(service, actor))[-1]

    assert isinstance(done, AnswerDone)
    assert done.truncated


@pytest.mark.parametrize("answer", ["NO", "Cut off [1"])
async def test_text_held_back_at_the_end_is_not_lost(
    service: AnswerService, actor: Membership, llm: FakeLLMClient, answer: str
) -> None:
    llm.deltas = [answer]

    events = await ask(service, actor)

    assert "".join(e.text for e in events if isinstance(e, AnswerDelta)) == answer
    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.answer == answer


# --- Insufficient context ---


def not_found(*, reranked: bool) -> list[AnswerEvent]:
    return [
        AnswerDelta(NOT_FOUND),
        AnswerDone(
            answer=NOT_FOUND,
            citations=[],
            insufficient_context=True,
            truncated=False,
            reranked=reranked,
        ),
    ]


async def test_no_results_skip_the_model(
    service: AnswerService, actor: Membership, search: FakeSearch, llm: FakeLLMClient
) -> None:
    search.chunks, search.rerank_scores = [], None

    assert await ask(service, actor) == [AnswerSources([]), *not_found(reranked=False)]
    assert llm.calls == []


async def test_low_relevance_skips_the_model(
    service: AnswerService, actor: Membership, search: FakeSearch, llm: FakeLLMClient
) -> None:
    search.rerank_scores = [0.39, 0.1]

    assert await ask(service, actor) == [AnswerSources([]), *not_found(reranked=True)]
    assert llm.calls == []


@pytest.mark.parametrize("scores", [[0.4, 0.1], None])
async def test_relevant_or_unscored_results_reach_the_model(
    service: AnswerService,
    actor: Membership,
    search: FakeSearch,
    llm: FakeLLMClient,
    scores: list[float] | None,
) -> None:
    """RRF scores say nothing about relevance, so without reranking the model decides."""
    search.rerank_scores = scores

    await ask(service, actor)

    assert len(llm.calls) == 1


@pytest.mark.parametrize("deltas", [["NO_ANSWER"], ["NO", "_ANS", "WER", ".\n"]])
async def test_no_answer_from_the_model_becomes_the_message(
    service: AnswerService,
    actor: Membership,
    search: FakeSearch,
    llm: FakeLLMClient,
    deltas: list[str],
) -> None:
    llm.deltas = deltas
    sources = [Source(1, search.chunks[0]), Source(2, search.chunks[1])]

    assert await ask(service, actor) == [AnswerSources(sources), *not_found(reranked=True)]


# --- Failures ---


async def test_search_errors_are_raised_before_any_event(
    service: AnswerService, actor: Membership, search: FakeSearch, llm: FakeLLMClient
) -> None:
    search.fail_with = InvalidInputError("The query must not be empty.")

    with pytest.raises(InvalidInputError):
        await service.answer(actor, "")

    assert llm.calls == []


FAILED = AnswerFailed(code="chat_unavailable", message="Chat is temporarily unavailable.")


@pytest.mark.parametrize(
    ("error", "level"),
    [
        (TemporaryFailureError("The chat model is unavailable (HTTP 503)."), logging.WARNING),
        (PermanentFailureError("The chat model rejected the request."), logging.ERROR),
    ],
)
async def test_a_model_failure_ends_the_stream_with_an_error_event(
    service: AnswerService,
    actor: Membership,
    llm: FakeLLMClient,
    caplog: pytest.LogCaptureFixture,
    error: TemporaryFailureError | PermanentFailureError,
    level: int,
) -> None:
    llm.deltas = ["Partial", " answer"]
    llm.fail_with = error

    before = await ask(service, actor)
    llm.fail_after = 1
    during = await ask(service, actor)

    assert [type(event) for event in before] == [AnswerSources, AnswerFailed]
    assert during[1:] == [AnswerDelta("Partial"), FAILED]
    records = [r for r in caplog.records if r.getMessage() == "answer failed"]
    assert [r.levelno for r in records] == [level, level]
    assert vars(records[0])["error"] == error.message


@pytest.mark.parametrize("truncated", [True, False])
@pytest.mark.parametrize("deltas", [[], [" \n"]])
async def test_an_empty_answer_is_a_failure(
    service: AnswerService,
    actor: Membership,
    llm: FakeLLMClient,
    caplog: pytest.LogCaptureFixture,
    deltas: list[str],
    truncated: bool,
) -> None:
    """For example when thinking used up the whole output limit."""
    llm.deltas, llm.truncated = deltas, truncated

    assert (await ask(service, actor))[-1] == FAILED
    [record] = [r for r in caplog.records if r.getMessage() == "answer failed"]
    assert vars(record)["truncated"] is truncated


async def test_closing_the_answer_closes_the_model_request(
    service: AnswerService, actor: Membership, llm: FakeLLMClient
) -> None:
    llm.deltas = ["One ", "two"]
    events = await service.answer(actor, "Why?")
    await anext(events)
    await anext(events)
    assert llm.closed == 0

    await events.aclose()

    assert llm.closed == 1


# --- Logging ---


async def test_an_answer_is_logged_without_any_text(
    service: AnswerService,
    actor: Membership,
    search: FakeSearch,
    llm: FakeLLMClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    search.chunks = [hit("SECRET CHUNK"), hit("SECRET CHUNK 2")]
    llm.deltas = ["SECRET ANSWER [1]."]

    await ask(service, actor, "SECRET QUESTION")

    [record] = [r for r in caplog.records if r.getMessage() == "answer"]
    fields = vars(record)
    expected = {
        "workspace_id": str(actor.workspace_id),
        "chunks_retrieved": 2,
        "chunks_sent": 2,
        "insufficient_context": False,
        "insufficient_reason": None,
        "citations": 1,
        "truncated": False,
        "input_tokens": 100,
        "output_tokens": 10,
    }
    assert {key: fields[key] for key in expected} == expected
    assert 0 <= fields["time_to_first_token_ms"] <= fields["duration_ms"]
    logged = " ".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "SECRET" not in logged
    assert "report.pdf" not in logged


@pytest.mark.parametrize("reason", ["no_results", "low_relevance", "model"])
async def test_the_log_says_why_the_context_was_insufficient(
    service: AnswerService,
    actor: Membership,
    search: FakeSearch,
    llm: FakeLLMClient,
    caplog: pytest.LogCaptureFixture,
    reason: str,
) -> None:
    caplog.set_level(logging.INFO)
    llm.deltas = ["NO_ANSWER"]
    if reason == "no_results":
        search.chunks, search.rerank_scores = [], None
    elif reason == "low_relevance":
        search.rerank_scores = [0.1, 0.0]

    await ask(service, actor)

    [record] = [r for r in caplog.records if r.getMessage() == "answer"]
    fields = vars(record)
    assert (fields["insufficient_context"], fields["insufficient_reason"]) == (True, reason)
    called = reason == "model"
    assert fields["chunks_sent"] == (2 if called else 0)
    assert (fields["time_to_first_token_ms"] is not None) is called
    assert fields["input_tokens"] == (100 if called else None)
