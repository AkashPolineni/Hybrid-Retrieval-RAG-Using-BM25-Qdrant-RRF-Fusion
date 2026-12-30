"""Embedding model wrapper (dense retrieval side of hybrid search)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def get_embedder(model_name: str) -> SentenceTransformer:
    # Imported here, not at module level, so the offline tests don't need torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(embedder: SentenceTransformer, texts: list[str], batch_size: int = 64) -> np.ndarray:
    return embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
