"""
Ranking metrics with binary relevance: a chunk is relevant or it isn't.

`ranked` is a list of chunk_ids, best first. `relevant` is the non-empty set of
chunk_ids a human marked as relevant to the question.
"""
from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant chunks that appear in the top k."""
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1 / position of the first relevant chunk, or 0 if none is in the top k.
    Its mean over all questions is MRR@k."""
    for position, chunk_id in enumerate(ranked[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Like recall, but a relevant chunk counts for less the lower it is
    ranked. Divided by the best possible score, so 1.0 is a perfect ranking."""
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, chunk_id in enumerate(ranked[:k], start=1)
        if chunk_id in relevant
    )
    best_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / math.log2(position + 1) for position in range(1, best_hits + 1))
    return dcg / ideal_dcg
