"""
All configuration in one place, loaded from environment variables (see
.env.example). Every default points at a free, self-hosted service.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ---- Service identity ----------------------------------------------
    app_name: str = "academic-rag"
    api_prefix: str = "/api/v1"

    # ---- SQLite (paper + citation metadata) ------------------------------
    database_url: str = "sqlite:///./data/academic_rag.db"

    # ---- Qdrant (vector store) --------------------------------------------
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "paper_chunks"

    # ---- BM25 (in-process, persisted to disk) ------------------------------
    bm25_index_path: str = "./data/bm25_index.pkl"

    # ---- GROBID (PDF + citation parsing) -------------------------------------
    grobid_url: str = "http://localhost:8070"
    grobid_timeout_s: int = 180

    # ---- Uploads and downloads -------------------------------------------------
    max_upload_mb: int = 50

    # ---- Embedding / reranking / verification models (all local, free) --------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"

    # ---- Chunking -------------------------------------------------------------
    chunk_size_chars: int = 800
    chunk_overlap_chars: int = 150

    # ---- Hybrid search / RRF ------------------------------------------------------
    rrf_k: int = 60
    dense_top_k: int = 20
    bm25_top_k: int = 20
    fused_top_k: int = 15
    rerank_top_k: int = 5

    # ---- Verification thresholds --------------------------------------------------
    entailment_threshold: float = 0.55
    contradiction_threshold: float = 0.40

    # ---- Ollama (local LLM, free) -----------------------------------------------
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_timeout_s: int = 120

    # ---- External free academic search APIs ---------------------------------------
    arxiv_api_url: str = "http://export.arxiv.org/api/query"
    semantic_scholar_api_url: str = "https://api.semanticscholar.org/graph/v1"
    # Optional: a free Semantic Scholar API key raises your rate limit.
    # Leave blank to use the unauthenticated (still free) tier.
    semantic_scholar_api_key: str = ""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
