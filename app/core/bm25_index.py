"""
BM25 lexical index. Kept in-process (rank_bm25) rather than a separate
Elasticsearch service — for an academic-paper corpus (thousands to tens of
thousands of chunks) this is plenty fast and has zero infrastructure cost.
If your corpus grows into the millions of chunks, swap this module for a
call to a self-hosted OpenSearch/Elasticsearch cluster (also free,
self-hosted) without touching anything else in the pipeline — retrieval.py
only depends on the tiny interface below.

rank_bm25 doesn't support incremental updates, so we keep the full chunk
corpus in memory/on disk and rebuild the BM25 object whenever chunks
change. This is cheap (milliseconds to seconds even at tens of thousands
of chunks) — the expensive parts of ingestion are GROBID parsing and
embedding, not this.
"""
from __future__ import annotations

import pickle
import re
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Store:
    """Thread-safe in-memory BM25 index with disk persistence."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.chunk_ids: list[str] = []
        self.texts: dict[str, str] = {}
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with self.path.open("rb") as f:
                data = pickle.load(f)
            self.chunk_ids = data["chunk_ids"]
            self.texts = data["texts"]
            self._rebuild()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "texts": self.texts}, f)

    def _rebuild(self) -> None:
        if not self.chunk_ids:
            self._bm25 = None
            return
        tokenized = [tokenize(self.texts[cid]) for cid in self.chunk_ids]
        self._bm25 = BM25Okapi(tokenized)

    def upsert_chunks(self, chunk_ids: list[str], texts: list[str]) -> None:
        with self._lock:
            for cid, text in zip(chunk_ids, texts):
                if cid not in self.texts:
                    self.chunk_ids.append(cid)
                self.texts[cid] = text
            self._rebuild()
            self._save()

    def delete_document(self, doc_id_prefix: str) -> None:
        with self._lock:
            keep = [cid for cid in self.chunk_ids if not cid.startswith(f"{doc_id_prefix}-")]
            self.chunk_ids = keep
            self.texts = {cid: self.texts[cid] for cid in keep}
            self._rebuild()
            self._save()

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        with self._lock:
            if self._bm25 is None:
                return []
            import numpy as np

            scores = self._bm25.get_scores(tokenize(query))
            ranked_idx = np.argsort(scores)[::-1][:top_k]
            return [(self.chunk_ids[i], float(scores[i])) for i in ranked_idx]