from __future__ import annotations

import hashlib
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import requests
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.config import Settings
from app.core import embeddings, fusion, generation, parsers, vector_store, web_search
from app.core.bm25_index import BM25Store
from app.core.chunking import Chunk, build_chunks_from_paper
from app.core.pdf_parsing import ParsedPaper
from app.core.reranker import RerankedChunk, Reranker
from app.core.verification import NLIVerifier
from app.db.models import Paper, PaperReference

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class DocumentTooLargeError(ValueError):
    pass


class ModelRegistry:
    """Loaded once at app startup, reused across requests. Loading a
    sentence-transformers model per-request would be far too slow."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder: SentenceTransformer = embeddings.get_embedder(settings.embedding_model)
        self.reranker = Reranker(settings.reranker_model)
        self.verifier = NLIVerifier(settings.nli_model)
        self.qdrant: QdrantClient = vector_store.get_client(settings.qdrant_host, settings.qdrant_port)
        vector_store.ensure_collection(self.qdrant, settings.qdrant_collection, settings.embedding_dim)
        self.bm25 = BM25Store(settings.bm25_index_path)
        self.ingest_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_document_bytes(
    data: bytes,
    filename: str,
    models: ModelRegistry,
    settings: Settings,
    db: Session,
    external_source: str | None = None,
    external_id: str | None = None,
) -> dict:
    # The id comes from the content, so the same file always maps to the same
    # document, whatever it is called.
    doc_id = f"doc-{hashlib.sha256(data).hexdigest()[:16]}"
    if _is_indexed(models, settings, db, doc_id):
        return _ingest_result(db, models, doc_id, already_indexed=True)

    paper = parsers.parse_document(data, filename, settings)
    chunks = build_chunks_from_paper(doc_id, paper, settings.chunk_size_chars, settings.chunk_overlap_chars)
    if not chunks:
        raise ValueError(f"No extractable text found in {filename}.")
    embs = embeddings.embed_texts(models.embedder, [c.text for c in chunks])

    # Parsing and embedding are slow and only touch local variables, so only
    # the writes are locked. Checking again inside the lock stops two
    # simultaneous uploads of one file from both writing it.
    with models.ingest_lock:
        if _is_indexed(models, settings, db, doc_id):
            return _ingest_result(db, models, doc_id, already_indexed=True)
        try:
            _remove_incomplete(models, settings, db, doc_id)
            _add_paper_rows(db, doc_id, paper, filename, external_source, external_id)
            db.flush()  # surface SQL errors before touching the search indexes
            _add_to_indexes(models, settings, chunks, embs)
            db.commit()
        except Exception:
            db.rollback()
            _remove_from_indexes(models, settings, doc_id)
            raise
    return _ingest_result(db, models, doc_id, already_indexed=False)


def _is_indexed(models: ModelRegistry, settings: Settings, db: Session, doc_id: str) -> bool:
    """True only if all three stores hold the document. The SQL row alone is
    not enough: the Qdrant volume or the BM25 file can be lost separately, and
    uploading the file again must then repair the index, not skip it."""
    if db.get(Paper, doc_id) is None:
        return False
    num_chunks = models.bm25.count_document(doc_id)
    return num_chunks > 0 and num_chunks == vector_store.count_document(
        models.qdrant, settings.qdrant_collection, doc_id
    )


def _remove_incomplete(models: ModelRegistry, settings: Settings, db: Session, doc_id: str) -> None:
    """Clear what an interrupted ingestion or a lost index left behind.
    Overwriting is not enough: with a larger chunk size there are fewer new
    chunks, and the extra old ones would stay searchable."""
    old_paper = db.get(Paper, doc_id)
    if old_paper is not None:
        db.delete(old_paper)
        db.flush()
    if vector_store.count_document(models.qdrant, settings.qdrant_collection, doc_id):
        vector_store.delete_document(models.qdrant, settings.qdrant_collection, doc_id)
    models.bm25.delete_document(doc_id)


def _add_paper_rows(
    db: Session,
    doc_id: str,
    paper: ParsedPaper,
    filename: str,
    external_source: str | None,
    external_id: str | None,
) -> None:
    """Metadata / citation graph."""
    db.add(
        Paper(
            doc_id=doc_id,
            title=paper.title,
            authors=paper.authors,
            abstract=paper.abstract,
            source_filename=filename,
            external_source=external_source,
            external_id=external_id,
        )
    )
    for ref_id, ref in paper.references.items():
        db.add(
            PaperReference(
                id=f"{doc_id}::{ref_id}",
                doc_id=doc_id,
                ref_id=ref_id,
                title=ref.title,
                authors=ref.authors,
                year=ref.year,
                doi=ref.doi,
            )
        )


def _add_to_indexes(models: ModelRegistry, settings: Settings, chunks: list[Chunk], embs) -> None:
    chunk_ids = [c.chunk_id for c in chunks]
    payloads = [
        {"doc_id": c.doc_id, "source": c.source, "section": c.section, "text": c.text, "cited_refs": c.cited_refs}
        for c in chunks
    ]
    vector_store.upsert_chunks(models.qdrant, settings.qdrant_collection, chunk_ids, embs, payloads)
    models.bm25.upsert_chunks(chunk_ids, [c.text for c in chunks])


def _remove_from_indexes(models: ModelRegistry, settings: Settings, doc_id: str) -> None:
    """Undo a half-finished ingestion. Qdrant, BM25 and SQL share no
    transaction, so this is a best effort: a failure here is logged rather
    than raised, to keep the original error visible. Uploading the file again
    clears any leftovers, because the id is derived from its content."""
    try:
        vector_store.delete_document(models.qdrant, settings.qdrant_collection, doc_id)
    except Exception:
        logger.exception("Could not remove %s from Qdrant", doc_id)
    try:
        models.bm25.delete_document(doc_id)
    except Exception:
        logger.exception("Could not remove %s from the BM25 index", doc_id)


def _ingest_result(db: Session, models: ModelRegistry, doc_id: str, already_indexed: bool) -> dict:
    paper = db.get(Paper, doc_id)
    return {
        "doc_id": doc_id,
        "title": paper.title,
        "authors": paper.authors or [],
        "num_chunks": models.bm25.count_document(doc_id),
        "num_references": len(paper.references),
        "already_indexed": already_indexed,
    }


def ingest_from_url(
    pdf_url: str,
    filename: str,
    models: ModelRegistry,
    settings: Settings,
    db: Session,
    external_source: str,
    external_id: str,
) -> dict:
    data = _download(pdf_url, settings.max_upload_mb * 1024 * 1024)
    return ingest_document_bytes(
        data, filename, models, settings, db, external_source=external_source, external_id=external_id
    )


def _download(url: str, max_bytes: int) -> bytes:
    """Stream the file so an oversized one is dropped at the limit instead of
    being read into memory first."""
    data = bytearray()
    with requests.get(url, timeout=60, stream=True) as resp:
        resp.raise_for_status()
        for block in resp.iter_content(chunk_size=64 * 1024):
            data.extend(block)
            if len(data) > max_bytes:
                raise DocumentTooLargeError(f"File is larger than {max_bytes // (1024 * 1024)} MB.")
    return bytes(data)


# ---------------------------------------------------------------------------
# Retrieval + reranking (shared by /search, /query and evals/)
# ---------------------------------------------------------------------------
@dataclass
class RetrievalStages:
    """The ranking after each stage, best first, so evals/ can score every
    stage of exactly the code that serves requests."""

    bm25: list[tuple[str, float]]
    dense: list[tuple[str, float]]
    fused: list[fusion.FusedResult]
    reranked: list[RerankedChunk]
    timings_ms: dict[str, float]

    def rankings(self) -> dict[str, list[str]]:
        """chunk_ids, best first, for each method compared in evals/."""
        return {
            "BM25": [chunk_id for chunk_id, _ in self.bm25],
            "Dense": [chunk_id for chunk_id, _ in self.dense],
            "RRF": [f.chunk_id for f in self.fused],
            "RRF + reranker": [r.chunk_id for r in self.reranked],
        }


@contextmanager
def _timed(timings_ms: dict[str, float], stage: str):
    start = time.perf_counter()
    yield
    timings_ms[stage] = (time.perf_counter() - start) * 1000


def run_retrieval(query: str, models: ModelRegistry, settings: Settings) -> RetrievalStages:
    timings_ms: dict[str, float] = {}

    with _timed(timings_ms, "embed"):
        q_emb = embeddings.embed_texts(models.embedder, [query])[0]
    with _timed(timings_ms, "dense"):
        dense_results = vector_store.dense_search(
            models.qdrant, settings.qdrant_collection, q_emb, settings.dense_top_k
        )
    with _timed(timings_ms, "bm25"):
        bm25_results = models.bm25.search(query, settings.bm25_top_k)
    with _timed(timings_ms, "fuse"):
        fused = fusion.reciprocal_rank_fusion(
            bm25_results, dense_results, settings.rrf_k, settings.fused_top_k
        )
    # pull chunk payloads back out of Qdrant for the fused candidate set
    with _timed(timings_ms, "fetch"):
        candidates = vector_store.fetch_chunks(
            models.qdrant, settings.qdrant_collection, [f.chunk_id for f in fused]
        )
    with _timed(timings_ms, "rerank"):
        reranked = models.reranker.rerank(query, candidates, top_k=len(candidates))

    return RetrievalStages(bm25_results, dense_results, fused, reranked, timings_ms)


def hybrid_search_and_rerank(query: str, models: ModelRegistry, settings: Settings, top_k: int):
    """Best top_k chunks (at most fused_top_k, the number that get reranked)."""
    return run_retrieval(query, models, settings).reranked[:top_k]


# ---------------------------------------------------------------------------
# Full RAG query with verification
# ---------------------------------------------------------------------------
def answer_query(question: str, models: ModelRegistry, settings: Settings):
    reranked = hybrid_search_and_rerank(question, models, settings, settings.rerank_top_k)
    context_chunks = [
        {"chunk_id": r.chunk_id, "text": r.text, "source": r.source, "section": r.section}
        for r in reranked
    ]

    answer = generation.generate_answer(
        question, context_chunks, settings.ollama_base_url, settings.ollama_model, settings.ollama_timeout_s
    )

    chunk_lookup_text = {c["chunk_id"]: c["text"] for c in context_chunks}
    verifications = models.verifier.verify_claims(
        answer.claims, chunk_lookup_text, settings.entailment_threshold, settings.contradiction_threshold
    )

    return reranked, answer.claims, verifications


# ---------------------------------------------------------------------------
# External discovery (free arXiv / Semantic Scholar search)
# ---------------------------------------------------------------------------
def search_external(query: str, source: str, settings: Settings, max_results: int):
    results = []
    if source in ("arxiv", "both"):
        results.extend(web_search.search_arxiv(query, settings.arxiv_api_url, max_results))
    if source in ("semantic_scholar", "both"):
        results.extend(
            web_search.search_semantic_scholar(
                query, settings.semantic_scholar_api_url, settings.semantic_scholar_api_key, max_results
            )
        )
    return results
