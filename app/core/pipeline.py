from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import requests
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.config import Settings
from app.core import embeddings, fusion, generation, pdf_parsing, vector_store, web_search
from app.core.bm25_index import BM25Store
from app.core.chunking import build_chunks_from_paper
from app.core.reranker import RerankedChunk, Reranker
from app.core.verification import NLIVerifier
from app.db.models import Paper, PaperReference

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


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


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_pdf_bytes(
    pdf_bytes: bytes,
    filename: str,
    models: ModelRegistry,
    settings: Settings,
    db: Session,
    external_source: str | None = None,
    external_id: str | None = None,
) -> dict:
    paper = pdf_parsing.parse_pdf(pdf_bytes, filename, settings.grobid_url, settings.grobid_timeout_s)

    doc_id = f"doc-{uuid.uuid4().hex[:12]}"
    chunks = build_chunks_from_paper(doc_id, paper, settings.chunk_size_chars, settings.chunk_overlap_chars)
    if not chunks:
        raise ValueError("GROBID returned no extractable text for this PDF.")

    # --- Dense index ---
    chunk_texts = [c.text for c in chunks]
    embs = embeddings.embed_texts(models.embedder, chunk_texts)
    payloads = [
        {"doc_id": c.doc_id, "source": c.source, "section": c.section, "text": c.text, "cited_refs": c.cited_refs}
        for c in chunks
    ]
    vector_store.upsert_chunks(
        models.qdrant, settings.qdrant_collection, [c.chunk_id for c in chunks], embs, payloads
    )

    # --- Sparse index ---
    models.bm25.upsert_chunks([c.chunk_id for c in chunks], chunk_texts)

    # --- Metadata / citation graph ---
    db_paper = Paper(
        doc_id=doc_id,
        title=paper.title,
        authors=paper.authors,
        abstract=paper.abstract,
        source_filename=filename,
        external_source=external_source,
        external_id=external_id,
    )
    db.add(db_paper)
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
    db.commit()

    return {
        "doc_id": doc_id,
        "title": paper.title,
        "authors": paper.authors,
        "num_chunks": len(chunks),
        "num_references": len(paper.references),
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
    resp = requests.get(pdf_url, timeout=60)
    resp.raise_for_status()
    return ingest_pdf_bytes(
        resp.content, filename, models, settings, db, external_source=external_source, external_id=external_id
    )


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
