"""Embedding model wrapper (dense retrieval side of hybrid search)."""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(embedder: SentenceTransformer, texts: list[str], batch_size: int = 64) -> np.ndarray:
    return embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")