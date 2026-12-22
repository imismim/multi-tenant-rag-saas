"""Reciprocal Rank Fusion: merges ranked lists without comparing their raw scores.

Each chunk scores the sum, over the rankings it appears in, of `1 / (k + rank)` with ranks
from 1. A larger `k` flattens the difference between top and lower ranks. Ties are broken by
chunk id, so the order is deterministic.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FusedRank:
    chunk_id: uuid.UUID
    score: float


def reciprocal_rank_fusion(rankings: Sequence[Sequence[uuid.UUID]], *, k: int) -> list[FusedRank]:
    """Best first. A chunk repeated within one ranking counts once, at its best rank."""
    if k <= 0:
        raise ValueError("The RRF constant k must be positive.")
    scores: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        seen: set[uuid.UUID] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [FusedRank(chunk_id=chunk_id, score=score) for chunk_id, score in ordered]
