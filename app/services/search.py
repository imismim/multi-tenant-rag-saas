"""Hybrid search over a workspace's chunks: vector and full-text retrieval, fused by
Reciprocal Rank Fusion, optionally reranked."""

import logging
import time
import uuid
from dataclasses import dataclass

from app.core.logging import get_logger
from app.domain.entities import ChunkHit, Membership
from app.domain.errors import (
    InvalidInputError,
    PermanentFailureError,
    ServiceUnavailableError,
    TemporaryFailureError,
)
from app.domain.fusion import FusedRank, reciprocal_rank_fusion
from app.domain.ports import Embedder, Reranker
from app.repositories.chunks import ChunkRepository

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SearchLimits:
    """Search parameters from config (`SEARCH_*`)."""

    candidates_per_retriever: int
    rrf_k: int
    default_top_k: int
    max_top_k: int
    max_query_chars: int
    hnsw_ef_search: int


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """One search result. `score` is `rerank_score` when reranked, else `rrf_score`."""

    rank: int
    score: float
    rrf_score: float
    rerank_score: float | None
    chunk: ChunkHit


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str  # as searched: stripped
    reranked: bool
    results: list[RankedChunk]


class SearchService:
    """Searches the caller's workspace. Takes the caller's `Membership` (from
    `WorkspaceService.authorize`), so the workspace id always comes from a verified
    membership; any member may search. `reranker` is None when reranking is disabled."""

    def __init__(
        self,
        *,
        chunks: ChunkRepository,
        embedder: Embedder,
        reranker: Reranker | None,
        limits: SearchLimits,
    ) -> None:
        self._chunks = chunks
        self._embedder = embedder
        self._reranker = reranker
        self._limits = limits

    async def search(self, actor: Membership, query: str, top_k: int | None = None) -> SearchResult:
        started = time.monotonic()
        query, top_k = self._validated(query, top_k)
        workspace_id = actor.workspace_id
        embedding = await self._embed(query, workspace_id=str(workspace_id))

        limit = self._limits.candidates_per_retriever
        by_vector = await self._chunks.vector_search(
            workspace_id, embedding, limit=limit, ef_search=self._limits.hnsw_ef_search
        )
        by_text = await self._chunks.text_search(workspace_id, query, limit=limit)
        hits = {hit.chunk_id: hit for hit in [*by_text, *by_vector]}
        fused = reciprocal_rank_fusion(
            [[hit.chunk_id for hit in by_vector], [hit.chunk_id for hit in by_text]],
            k=self._limits.rrf_k,
        )

        rerank_scores = await self._rerank(query, fused, hits, workspace_id=str(workspace_id))
        ordered = list(range(len(fused)))  # positions in `fused`, best first
        if rerank_scores is not None:
            # Stable sort: equal rerank scores keep the fused order.
            ordered.sort(key=lambda position: -rerank_scores[position])
        results = [
            _ranked(rank, fused[position], hits, rerank_scores, position)
            for rank, position in enumerate(ordered[:top_k], start=1)
        ]

        logger.info(
            "search",
            extra={
                "workspace_id": str(workspace_id),
                "top_k": top_k,
                "vector_candidates": len(by_vector),
                "text_candidates": len(by_text),
                "results": len(results),
                "reranked": rerank_scores is not None,
                "duration_ms": round((time.monotonic() - started) * 1000, 1),
            },
        )
        return SearchResult(query=query, reranked=rerank_scores is not None, results=results)

    def _validated(self, query: str, top_k: int | None) -> tuple[str, int]:
        query = query.strip()
        if not query:
            raise InvalidInputError("The query must not be empty.")
        if len(query) > self._limits.max_query_chars:
            raise InvalidInputError(
                f"The query must be at most {self._limits.max_query_chars} characters."
            )
        if top_k is None:
            top_k = self._limits.default_top_k
        if not 1 <= top_k <= self._limits.max_top_k:
            raise InvalidInputError(f"top_k must be between 1 and {self._limits.max_top_k}.")
        return query, top_k

    async def _embed(self, query: str, *, workspace_id: str) -> list[float]:
        try:
            return await self._embedder.embed_query(query)
        except (TemporaryFailureError, PermanentFailureError) as exc:
            logger.error(
                "query embedding failed",
                extra={"workspace_id": workspace_id, "error_type": type(exc).__name__},
            )
            raise ServiceUnavailableError(
                "Search is temporarily unavailable.", code="search_unavailable"
            ) from exc

    async def _rerank(
        self,
        query: str,
        fused: list[FusedRank],
        hits: dict[uuid.UUID, ChunkHit],
        *,
        workspace_id: str,
    ) -> list[float] | None:
        """Rerank scores in the order of `fused`, or None to keep the fused order."""
        if self._reranker is None or not fused:
            return None
        try:
            return await self._reranker.rerank(query, [hits[f.chunk_id].text for f in fused])
        except (TemporaryFailureError, PermanentFailureError) as exc:
            # A temporary outage is expected now and then; a rejected request is a bug or a
            # configuration error someone has to fix. Either way the fused order still works.
            level = logging.WARNING if isinstance(exc, TemporaryFailureError) else logging.ERROR
            logger.log(
                level,
                "reranking failed",
                extra={"workspace_id": workspace_id, "error_type": type(exc).__name__},
            )
            return None


def _ranked(
    rank: int,
    fused: FusedRank,
    hits: dict[uuid.UUID, ChunkHit],
    rerank_scores: list[float] | None,
    position: int,
) -> RankedChunk:
    rerank_score = None if rerank_scores is None else rerank_scores[position]
    return RankedChunk(
        rank=rank,
        score=fused.score if rerank_score is None else rerank_score,
        rrf_score=fused.score,
        rerank_score=rerank_score,
        chunk=hits[fused.chunk_id],
    )
