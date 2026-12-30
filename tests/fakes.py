"""
Stand-ins for the ML models, so the pipeline can be tested without torch or
model downloads. They are deterministic but NOT meaningful models: any
retrieval score computed with them says nothing about real quality.
"""
from __future__ import annotations

import hashlib

import numpy as np

from app.core.bm25_index import tokenize
from app.core.reranker import Reranker


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts, **_kwargs):
        vectors = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.md5(token.encode()).hexdigest()
                vectors[row, int(digest, 16) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)


class FakeCrossEncoder:
    """Scores a (query, text) pair by the share of query words in the text."""

    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            wanted = set(tokenize(query))
            scores.append(len(wanted & set(tokenize(text))) / max(len(wanted), 1))
        return np.array(scores)


def fake_reranker() -> Reranker:
    """The real Reranker class (sorting, truncation) around the fake model."""
    reranker = Reranker.__new__(Reranker)
    reranker.model = FakeCrossEncoder()
    return reranker
