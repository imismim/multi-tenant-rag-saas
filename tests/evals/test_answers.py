import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import cast

import pytest

from app.domain.entities import ChunkHit, Membership, WorkspaceRole
from app.services.answers import (
    AnswerDone,
    AnswerEvent,
    AnswerFailed,
    AnswerLimits,
    AnswerService,
    Source,
)
from app.services.search import RankedChunk, SearchResult, SearchService
from evals.answers import AnswerResult, RecordedSearch, answers_report, has_facts, run_answers
from evals.dataset import Question
from tests.fakes import FakeLLMClient

ANSWERABLE = Question("window", "How long?", "eu.md", "within 23 days", (("23",),), ("en",))
UNANSWERABLE = Question("cup", "Who won?", None, None, (), ("en",))
ACTOR = Membership(uuid.uuid4(), uuid.uuid4(), WorkspaceRole.MEMBER, datetime.now(UTC))


def done(answer: str, *cited: tuple[str, str], refused: bool = False) -> AnswerDone:
    sources = [
        Source(number, ChunkHit(uuid.uuid4(), uuid.uuid4(), filename, 0, None, text, 1.0))
        for number, (filename, text) in enumerate(cited, start=1)
    ]
    return AnswerDone(answer, sources, refused, truncated=False, reranked=True)


@pytest.mark.parametrize(
    ("answer", "facts", "expected"),
    [
        ("You have 23 days [1].", [["23"]], True),
        ("Twenty-Three days.", [["23", "twenty-three"]], True),
        ("Within 23.", [["23"]], True),
        ("You have 123 days.", [["23"]], False),
        ("It costs 4.90 euros.", [["4"]], False),
        ("It costs 5.4 euros.", [["4"]], False),
        ("Years of cover [4].", [["4"]], False),  # a citation marker is not a fact
        ("23 days.", [["23"], ["delivery"]], False),  # every group is needed
    ],
)
def test_facts(answer: str, facts: list[list[str]], expected: bool) -> None:
    assert has_facts(answer, facts) is expected


def test_checks_of_an_answerable_question() -> None:
    good = AnswerResult(ANSWERABLE, done("23 days [1]", ("eu.md", "Return within 23 days.")))
    assert (good.refusal_ok, good.citation_ok, good.facts_ok) == (True, True, True)

    wrong = AnswerResult(ANSWERABLE, done("45 days [1]", ("us.md", "within 23 days")))
    assert (wrong.refusal_ok, wrong.citation_ok, wrong.facts_ok) == (True, False, False)

    assert not AnswerResult(ANSWERABLE, done("Not found.", refused=True)).refusal_ok


def test_an_unanswerable_question_must_be_refused() -> None:
    assert AnswerResult(UNANSWERABLE, done("Not found.", refused=True)).refusal_ok
    assert not AnswerResult(UNANSWERABLE, done("France.")).refusal_ok


def test_the_report_separates_model_errors_from_wrong_answers() -> None:
    report = answers_report(
        [
            AnswerResult(ANSWERABLE, done("45 days.", ("eu.md", "within 23 days"))),
            AnswerResult(ANSWERABLE, None),
            AnswerResult(UNANSWERABLE, done("France.")),
        ]
    )

    assert "answerable, answered: 1 of 1" in report
    assert "states the facts: 0 of 1" in report
    assert "unanswerable, refused: 0 of 1" in report
    assert "model errors (not counted above): 1" in report
    assert "window (facts): 45 days." in report
    assert "window (model error)" in report
    assert "cup (not refused): France." in report


async def test_failed_answers_are_retried_and_then_reported_as_errors() -> None:
    class Service:
        def __init__(self, failures: int) -> None:
            self.failures = failures

        async def answer(self, actor: Membership, question: str) -> AsyncGenerator[AnswerEvent]:
            async def events() -> AsyncGenerator[AnswerEvent]:
                self.failures -= 1
                yield AnswerFailed() if self.failures >= 0 else done("23")

            return events()

    async def ask(failures: int) -> AnswerDone | None:
        service = cast(AnswerService, Service(failures))
        [result] = await run_answers(service, ACTOR, [ANSWERABLE], retry_delays=(0, 0))
        return result.done

    assert await ask(2) == done("23")
    assert await ask(3) is None


async def test_answers_use_the_results_found_earlier() -> None:
    evidence = ChunkHit(uuid.uuid4(), uuid.uuid4(), "eu.md", 0, None, "within 23 days", 1.0)
    ranked = RankedChunk(rank=1, score=0.9, rrf_score=0.1, rerank_score=0.9, chunk=evidence)
    found = SearchResult(query=ANSWERABLE.text, reranked=True, results=[ranked])
    llm = FakeLLMClient()
    llm.deltas = ["23 days [1]."]
    service = AnswerService(
        search=cast(SearchService, RecordedSearch({ANSWERABLE.text: found})),
        llm=llm,
        limits=AnswerLimits(context_chunks=8, max_context_chars=1000, min_rerank_score=0.4),
    )
    lines: list[str] = []

    [result] = await run_answers(service, ACTOR, [ANSWERABLE], progress=lines.append)

    assert (result.refusal_ok, result.citation_ok, result.facts_ok) == (True, True, True)
    assert lines == ["answered 1 of 1\n"]
