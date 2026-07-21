"""Reciprocal Rank Fusion: merges BM25 + dense-search rankings without
needing to normalize their incompatible score scales."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FusedResult:
    chunk_id: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def reciprocal_rank_fusion(
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    k: int,
    top_k: int,
) -> list[FusedResult]:
    fused: dict[str, FusedResult] = {}

    for rank, (chunk_id, _score) in enumerate(bm25_results):
        r = fused.setdefault(chunk_id, FusedResult(chunk_id=chunk_id, score=0.0))
        r.bm25_rank = rank
        r.score += 1.0 / (k + rank + 1)

    for rank, (chunk_id, _score) in enumerate(dense_results):
        r = fused.setdefault(chunk_id, FusedResult(chunk_id=chunk_id, score=0.0))
        r.dense_rank = rank
        r.score += 1.0 / (k + rank + 1)

    ranked = sorted(fused.values(), key=lambda r: r.score, reverse=True)
    return ranked[:top_k]