import pytest

from evals.metrics import hit_rate, mean_reciprocal_rank

RANKS = [1, 3, None, 9]  # rank of the first relevant chunk per question; None: not found


@pytest.mark.parametrize(("k", "expected"), [(1, 0.25), (3, 0.5), (8, 0.5), (9, 0.75)])
def test_hit_rate_counts_questions_answered_within_k(k: int, expected: float) -> None:
    assert hit_rate(RANKS, k) == expected


def test_mrr_averages_reciprocal_ranks_and_ignores_ranks_beyond_k() -> None:
    assert mean_reciprocal_rank(RANKS, 10) == pytest.approx((1 + 1 / 3 + 0 + 1 / 9) / 4)
    assert mean_reciprocal_rank(RANKS, 8) == pytest.approx((1 + 1 / 3) / 4)


def test_metrics_need_at_least_one_question() -> None:
    with pytest.raises(ValueError, match="no questions"):
        hit_rate([], 1)
    with pytest.raises(ValueError, match="no questions"):
        mean_reciprocal_rank([], 1)
