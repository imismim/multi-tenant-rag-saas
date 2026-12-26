import uuid

import pytest

from app.domain.fusion import FusedRank, reciprocal_rank_fusion

A, B, C, D = (uuid.UUID(int=i) for i in range(1, 5))


def test_each_chunk_scores_the_sum_over_the_rankings_it_appears_in() -> None:
    fused = reciprocal_rank_fusion([[A, B, C], [B, D]], k=60)

    assert fused == [
        FusedRank(chunk_id=B, score=pytest.approx(1 / 62 + 1 / 61)),
        FusedRank(chunk_id=A, score=pytest.approx(1 / 61)),
        FusedRank(chunk_id=D, score=pytest.approx(1 / 62)),
        FusedRank(chunk_id=C, score=pytest.approx(1 / 63)),
    ]


def test_k_flattens_or_sharpens_the_rank_differences() -> None:
    [first, second] = reciprocal_rank_fusion([[A, B]], k=1)

    assert (first.score, second.score) == (pytest.approx(1 / 2), pytest.approx(1 / 3))


def test_a_chunk_found_by_both_retrievers_beats_one_ranked_first_by_only_one() -> None:
    fused = reciprocal_rank_fusion([[A, C], [B, C]], k=60)

    assert fused[0].chunk_id == C


def test_ties_are_broken_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion([[D], [A]], k=60)

    assert [f.chunk_id for f in fused] == [A, D]


def test_a_repeated_chunk_counts_once_per_ranking_at_its_best_rank() -> None:
    fused = reciprocal_rank_fusion([[A, B, A]], k=60)

    assert fused == [
        FusedRank(chunk_id=A, score=pytest.approx(1 / 61)),
        FusedRank(chunk_id=B, score=pytest.approx(1 / 62)),
    ]


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_no_candidates_fuse_to_nothing(rankings: list[list[uuid.UUID]]) -> None:
    assert reciprocal_rank_fusion(rankings, k=60) == []


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([[A]], k=0)
