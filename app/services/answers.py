"""Answers a question from a workspace's documents, streamed, with citations."""

import logging
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal

from app.core.logging import get_logger
from app.domain.citations import CitationParser
from app.domain.entities import ChunkHit, Membership
from app.domain.errors import PermanentFailureError, TemporaryFailureError
from app.domain.llm import Completed, TextDelta
from app.domain.ports import LLMClient
from app.domain.prompting import SYSTEM_INSTRUCTION, NoAnswerGate, Prompt, build_prompt
from app.services.search import SearchResult, SearchService

logger = get_logger(__name__)

INSUFFICIENT_CONTEXT_MESSAGE = "I couldn't find the answer in this workspace's documents."

InsufficientReason = Literal["no_results", "low_relevance", "model"]


@dataclass(frozen=True, slots=True)
class AnswerLimits:
    """Answer parameters from config (`CHAT_*`)."""

    context_chunks: int
    max_context_chars: int
    min_rerank_score: float


@dataclass(frozen=True, slots=True)
class Source:
    """A chunk given to the model; `number` is what citation markers refer to."""

    number: int
    chunk: ChunkHit


@dataclass(frozen=True, slots=True)
class AnswerSources:
    """Always the first event. Empty when the model was not asked."""

    sources: list[Source]


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    text: str


@dataclass(frozen=True, slots=True)
class AnswerDone:
    """The last event of a successful answer. `answer` is all the deltas joined."""

    answer: str
    citations: list[Source]  # each cited source once, in order of first use
    insufficient_context: bool
    truncated: bool
    reranked: bool


@dataclass(frozen=True, slots=True)
class AnswerFailed:
    """The last event when the model failed. Generic; the cause is only logged."""

    code: str = "chat_unavailable"
    message: str = "Chat is temporarily unavailable."


type AnswerEvent = AnswerSources | AnswerDelta | AnswerDone | AnswerFailed


class AnswerService:
    """Like `SearchService`, takes the caller's verified `Membership`; any member may ask."""

    def __init__(self, *, search: SearchService, llm: LLMClient, limits: AnswerLimits) -> None:
        self._search = search
        self._llm = llm
        self._limits = limits

    async def answer(self, actor: Membership, question: str) -> AsyncGenerator[AnswerEvent]:
        """Retrieve first, then return the stream of events.

        Retrieval errors are raised here, before anything is streamed. The returned
        generator makes no database queries, so it may outlive the request's session.
        """
        started = time.monotonic()
        found = await self._search.search(actor, question, top_k=self._limits.context_chunks)
        log = _AnswerLog(str(actor.workspace_id), len(found.results), started)
        reason = self._insufficient(found)
        if reason is not None:
            return _without_model(found, reason, log)
        prompt = build_prompt(
            found.query,
            [ranked.chunk for ranked in found.results],
            max_context_chars=self._limits.max_context_chars,
        )
        return self._with_model(prompt, found.reranked, log)

    def _insufficient(self, found: SearchResult) -> InsufficientReason | None:
        if not found.results:
            return "no_results"
        # Only rerank scores measure relevance; RRF scores just reflect the ranks.
        best = found.results[0].rerank_score
        if best is not None and best < self._limits.min_rerank_score:
            return "low_relevance"
        return None

    async def _with_model(
        self, prompt: Prompt, reranked: bool, log: "_AnswerLog"
    ) -> AsyncGenerator[AnswerEvent]:
        sources = [Source(number, chunk) for number, chunk in enumerate(prompt.sources, start=1)]
        log.chunks_sent = len(sources)
        yield AnswerSources(sources)

        gate = NoAnswerGate()
        citations = CitationParser(len(sources))
        parts: list[str] = []
        try:
            async with aclosing(
                self._llm.stream(system=SYSTEM_INSTRUCTION, prompt=prompt.text)
            ) as events:
                async for event in events:
                    match event:
                        case TextDelta(text):
                            log.first_token()
                            shown = citations.feed(gate.feed(text))
                        case Completed():
                            log.completed = event
                            shown = citations.feed(gate.finish()) + citations.finish()
                    if shown:
                        parts.append(shown)
                        yield AnswerDelta(shown)
        except (TemporaryFailureError, PermanentFailureError) as exc:
            log.failed(exc)
            yield AnswerFailed()
            return

        if gate.no_answer:
            for reply in _insufficient_context(reranked):
                yield reply
            log.answered(citations=0, reason="model")
            return
        answer = "".join(parts)
        if not answer.strip():
            log.failed(None)
            yield AnswerFailed()
            return
        cited = [sources[number - 1] for number in citations.cited]
        log.answered(citations=len(cited), reason=None)
        yield AnswerDone(
            answer=answer,
            citations=cited,
            insufficient_context=False,
            truncated=log.truncated,
            reranked=reranked,
        )


async def _without_model(
    found: SearchResult, reason: InsufficientReason, log: "_AnswerLog"
) -> AsyncGenerator[AnswerEvent]:
    log.answered(citations=0, reason=reason)
    yield AnswerSources([])
    for reply in _insufficient_context(found.reranked):
        yield reply


def _insufficient_context(reranked: bool) -> tuple[AnswerDelta, AnswerDone]:
    return AnswerDelta(INSUFFICIENT_CONTEXT_MESSAGE), AnswerDone(
        answer=INSUFFICIENT_CONTEXT_MESSAGE,
        citations=[],
        insufficient_context=True,
        truncated=False,
        reranked=reranked,
    )


class _AnswerLog:
    """Collects one answer's numbers and logs them once. Never given any text."""

    def __init__(self, workspace_id: str, chunks_retrieved: int, started: float) -> None:
        self._workspace_id = workspace_id
        self._chunks_retrieved = chunks_retrieved
        self._started = started
        self._first_token_ms: float | None = None
        self.chunks_sent = 0
        self.completed: Completed | None = None

    @property
    def truncated(self) -> bool:
        return self.completed is not None and self.completed.truncated

    def first_token(self) -> None:
        if self._first_token_ms is None:
            self._first_token_ms = self._elapsed_ms()

    def answered(self, *, citations: int, reason: InsufficientReason | None) -> None:
        logger.info(
            "answer",
            extra={
                **self._fields(),
                "insufficient_context": reason is not None,
                "insufficient_reason": reason,
                "citations": citations,
            },
        )

    def failed(self, exc: TemporaryFailureError | PermanentFailureError | None) -> None:
        """`exc` is None when the model completed without writing anything."""
        # As for reranking: outages happen, anything else needs someone to fix it.
        level = logging.WARNING if isinstance(exc, TemporaryFailureError) else logging.ERROR
        logger.log(
            level,
            "answer failed",
            extra={
                **self._fields(),
                "error_type": None if exc is None else type(exc).__name__,
                # Adapters keep secrets and user text out of their messages.
                "error": "The chat model wrote no answer." if exc is None else exc.message,
            },
        )

    def _fields(self) -> dict[str, object]:
        completed = self.completed
        return {
            "workspace_id": self._workspace_id,
            "chunks_retrieved": self._chunks_retrieved,
            "chunks_sent": self.chunks_sent,
            "truncated": self.truncated,
            "input_tokens": None if completed is None else completed.input_tokens,
            "output_tokens": None if completed is None else completed.output_tokens,
            "time_to_first_token_ms": self._first_token_ms,
            "duration_ms": self._elapsed_ms(),
        }

    def _elapsed_ms(self) -> float:
        return round((time.monotonic() - self._started) * 1000, 1)
