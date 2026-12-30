"""Cross-encoder reranking of the fused candidate set (see the earlier
project's reranker.py for the full rationale — same approach here)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RerankedChunk:
    chunk_id: str
    text: str
    source: str
    section: str
    cited_refs: list[str]
    rerank_score: float


class Reranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # lazy: see embeddings.get_embedder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[RerankedChunk]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        reranked = [
            RerankedChunk(
                chunk_id=c["chunk_id"],
                text=c["text"],
                source=c["source"],
                section=c.get("section", ""),
                cited_refs=c.get("cited_refs", []),
                rerank_score=float(score),
            )
            for c, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return reranked[:top_k]
