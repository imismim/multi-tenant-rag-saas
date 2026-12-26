"""Ranking metrics. A question's rank is that of its first relevant result, from 1, or None."""

from collections.abc import Sequence


def hit_rate(ranks: Sequence[int | None], k: int) -> float:
    """The share of questions with a relevant result among the first `k`."""
    return _mean([float(rank is not None and rank <= k) for rank in ranks])


def mean_reciprocal_rank(ranks: Sequence[int | None], k: int) -> float:
    """The mean of `1 / rank`, counting 0 when nothing relevant is among the first `k`."""
    return _mean([1 / rank if rank is not None and rank <= k else 0.0 for rank in ranks])


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("There are no questions to average over.")
    return sum(values) / len(values)
