"""The answer run: ask the chat model every question and check the answers by rules."""

import asyncio
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.domain.entities import Membership
from app.services.answers import AnswerDone, AnswerService
from app.services.search import SearchResult
from evals.dataset import Question, contains_evidence

# Waits after a failed answer; long enough for a per-minute rate limit to pass.
RETRY_DELAYS_SECONDS = (5.0, 30.0, 60.0)

_CITATION_MARKER = re.compile(r"\[\d+\]")


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """`done` is None when the model kept failing; that is an error, not a wrong answer."""

    question: Question
    done: AnswerDone | None

    @property
    def refusal_ok(self) -> bool:
        """Refused exactly when the corpus does not hold the answer."""
        return self.done is not None and (
            self.done.insufficient_context is not self.question.answerable
        )

    @property
    def citation_ok(self) -> bool:
        """A cited chunk contains the evidence."""
        return self.done is not None and any(
            contains_evidence(self.question, source.chunk.filename, source.chunk.text)
            for source in self.done.citations
        )

    @property
    def facts_ok(self) -> bool:
        """The answer states every expected fact."""
        return self.done is not None and has_facts(self.done.answer, self.question.facts)


class RecordedSearch:
    """Stands in for `SearchService` with results found earlier, by question.

    The model needs minutes for all questions; searching first means that no database
    transaction, with its locks, stays open meanwhile.
    """

    def __init__(self, found: Mapping[str, SearchResult]) -> None:
        self._found = found

    async def search(self, actor: Membership, query: str, top_k: int | None = None) -> SearchResult:
        return self._found[query]


def has_facts(answer: str, facts: Sequence[Sequence[str]]) -> bool:
    """Whether `answer` has an alternative of every group, ignoring case and citation markers.

    A number must stand alone: "4" is found in "4 years" but not in "45", "4.90" or "[4]".
    """
    text = _CITATION_MARKER.sub("", answer)
    return all(any(_states(text, alternative) for alternative in group) for group in facts)


async def run_answers(
    service: AnswerService,
    actor: Membership,
    questions: Sequence[Question],
    *,
    retry_delays: Sequence[float] = RETRY_DELAYS_SECONDS,
    progress: Callable[[str], object] = lambda line: None,
) -> list[AnswerResult]:
    """One question at a time, to stay within the model's rate limit."""
    results: list[AnswerResult] = []
    for number, question in enumerate(questions, start=1):
        done = await _answer(service, actor, question.text, retry_delays)
        results.append(AnswerResult(question, done))
        progress(f"answered {number} of {len(questions)}\n")
    return results


def answers_report(results: Sequence[AnswerResult]) -> str:
    completed = [result for result in results if result.done is not None]
    answerable = [result for result in completed if result.question.answerable]
    unanswerable = [result for result in completed if not result.question.answerable]
    lines = [
        "Answers:",
        f"- answerable, answered: {_count(result.refusal_ok for result in answerable)}",
        f"- answerable, cites the evidence: {_count(result.citation_ok for result in answerable)}",
        f"- answerable, states the facts: {_count(result.facts_ok for result in answerable)}",
        f"- unanswerable, refused: {_count(result.refusal_ok for result in unanswerable)}",
        f"- model errors (not counted above): {len(results) - len(completed)}",
    ]
    for result in results:
        if problems := _problems(result):
            text = "" if result.done is None else ": " + " ".join(result.done.answer.split())
            lines.append(f"  {result.question.id} ({', '.join(problems)}){text}")
    return "\n".join(lines) + "\n"


async def _answer(
    service: AnswerService, actor: Membership, text: str, retry_delays: Sequence[float]
) -> AnswerDone | None:
    for delay in (*retry_delays, None):
        async for event in await service.answer(actor, text):
            if isinstance(event, AnswerDone):
                return event
        if delay is not None:
            await asyncio.sleep(delay)
    return None


def _problems(result: AnswerResult) -> list[str]:
    if result.done is None:
        return ["model error"]
    if not result.refusal_ok:
        return ["refused" if result.question.answerable else "not refused"]
    if not result.question.answerable:
        return []
    checks = {"citation": result.citation_ok, "facts": result.facts_ok}
    return [name for name, passed in checks.items() if not passed]


def _count(checks: Iterable[bool]) -> str:
    passed = list(checks)
    return f"{sum(passed)} of {len(passed)}"


def _states(text: str, fact: str) -> bool:
    before = r"(?<!\d)(?<!\d[.,])" if fact[0].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if fact[-1].isdigit() else ""
    return re.search(before + re.escape(fact) + after, text, re.IGNORECASE) is not None
