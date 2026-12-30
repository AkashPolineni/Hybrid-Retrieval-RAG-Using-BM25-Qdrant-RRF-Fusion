"""Every expected value here is worked out by hand in the comments."""
import pytest

from evals.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_counts_relevant_chunks_in_the_top_k():
    relevant = {"b", "d", "z"}  # z was never retrieved
    assert recall_at_k(RANKED, relevant, 1) == 0
    assert recall_at_k(RANKED, relevant, 3) == pytest.approx(1 / 3)  # b
    assert recall_at_k(RANKED, relevant, 5) == pytest.approx(2 / 3)  # b, d


def test_reciprocal_rank_uses_the_first_relevant_position():
    assert reciprocal_rank_at_k(RANKED, {"a"}, 5) == 1
    assert reciprocal_rank_at_k(RANKED, {"c", "e"}, 5) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(RANKED, {"c"}, 2) == 0  # position 3 is past the cutoff


def test_ndcg_worked_example():
    # Relevant at positions 2 and 3:
    #   DCG   = 1/log2(3) + 1/log2(4) = 0.63093 + 0.5     = 1.13093
    #   ideal = 1/log2(2) + 1/log2(3) = 1       + 0.63093 = 1.63093
    #   nDCG  = 1.13093 / 1.63093 = 0.69343
    assert ndcg_at_k(RANKED, {"b", "c"}, 5) == pytest.approx(0.69343, abs=1e-5)


def test_ndcg_ideal_is_limited_to_k_results():
    # Three relevant chunks but only two slots: filling both is a perfect score.
    assert ndcg_at_k(RANKED, {"a", "b", "c"}, 2) == pytest.approx(1.0)


def test_ndcg_counts_relevant_chunks_that_were_never_retrieved():
    # DCG = 1 (a at position 1), ideal = 1 + 0.63093, so 1 / 1.63093 = 0.61315
    assert ndcg_at_k(RANKED, {"a", "z"}, 5) == pytest.approx(0.61315, abs=1e-5)


def test_nothing_retrieved_scores_zero():
    for metric in (recall_at_k, reciprocal_rank_at_k, ndcg_at_k):
        assert metric([], {"a"}, 5) == 0
