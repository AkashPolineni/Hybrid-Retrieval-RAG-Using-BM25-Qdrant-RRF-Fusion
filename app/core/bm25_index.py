"""
BM25 lexical index. Kept in-process (rank_bm25) rather than a separate
Elasticsearch service — for an academic-paper corpus (thousands to tens of
thousands of chunks) this is plenty fast and has zero infrastructure cost.
If your corpus grows into the millions of chunks, swap this module for a
call to a self-hosted OpenSearch/Elasticsearch cluster (also free,
self-hosted) without touching anything else in the pipeline — pipeline.py
only depends on the tiny interface below.

rank_bm25 doesn't support incremental updates, so we keep the full chunk
corpus in memory/on disk and rebuild the BM25 object whenever chunks
change. This is cheap (milliseconds to seconds even at tens of thousands
of chunks) — the expensive parts of ingestion are GROBID parsing and
embedding, not this.

The lock covers threads, not processes: run the API with a single uvicorn
worker, because a second worker would keep its own copy of the index and
overwrite the file.
"""
from __future__ import annotations

import os
import pickle
import re
import threading
from pathlib import Path

import numpy as np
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
            self._bm25 = self._build(self.chunk_ids, self.texts)

    def _save(self, chunk_ids: list[str], texts: dict[str, str]) -> None:
        # Write to a temp file, then rename over the old one. The rename is
        # atomic, so a crash mid-write can't leave a truncated index behind.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with tmp_path.open("wb") as f:
            pickle.dump({"chunk_ids": chunk_ids, "texts": texts}, f)
        os.replace(tmp_path, self.path)

    @staticmethod
    def _build(chunk_ids: list[str], texts: dict[str, str]) -> BM25Okapi | None:
        tokenized = [tokenize(texts[cid]) for cid in chunk_ids]
        if not any(tokenized):  # BM25Okapi divides by zero on an empty vocabulary
            return None
        return BM25Okapi(tokenized)

    def _replace(self, chunk_ids: list[str], texts: dict[str, str]) -> None:
        """Build and save the new state first, swap it in last: if either step
        fails, memory and disk both still hold the old index."""
        bm25 = self._build(chunk_ids, texts)
        self._save(chunk_ids, texts)
        self.chunk_ids, self.texts, self._bm25 = chunk_ids, texts, bm25

    def upsert_chunks(self, chunk_ids: list[str], texts: list[str]) -> None:
        with self._lock:
            new_texts = {**self.texts, **dict(zip(chunk_ids, texts, strict=True))}
            self._replace(list(new_texts), new_texts)

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            keep = [cid for cid in self.chunk_ids if not cid.startswith(f"{doc_id}-")]
            if len(keep) != len(self.chunk_ids):
                self._replace(keep, {cid: self.texts[cid] for cid in keep})

    def count_document(self, doc_id: str) -> int:
        with self._lock:
            return sum(cid.startswith(f"{doc_id}-") for cid in self.chunk_ids)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        with self._lock:
            if self._bm25 is None:
                return []
            query_tokens = tokenize(query)
            scores = self._bm25.get_scores(query_tokens)
            ranked_idx = np.argsort(-scores, kind="stable")
            # Drop chunks sharing no word with the query, or RRF would reward
            # them for a rank they only hold because the list was padded.
            # (score > 0 is the wrong test: BM25Okapi can score a real match
            # zero or below when the word is in about half the chunks or more.)
            matches = [
                i for i in ranked_idx if any(t in self._bm25.doc_freqs[i] for t in query_tokens)
            ]
            return [(self.chunk_ids[i], float(scores[i])) for i in matches[:top_k]]
