from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import documents, external, health, query, search
from app.config import settings
from app.core.pipeline import ModelRegistry
from app.db.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load every ML model exactly once, at process startup, and stash it on
    # app.state. Loading a sentence-transformers/cross-encoder model takes
    # a second or two — doing that per-request would make every API call
    # unusably slow.
    init_db()
    app.state.models = ModelRegistry(settings)
    yield
    # (nothing to tear down — Qdrant/GROBID/Ollama are separate services)


app = FastAPI(
    title=settings.app_name,
    description=(
        "Hybrid search RAG for academic papers: GROBID PDF/citation parsing, "
        "BM25 + dense hybrid retrieval, cross-encoder reranking, local LLM "
        "generation, and NLI-based citation verification. 100% free/self-hosted."
    ),
    lifespan=lifespan,
)

app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(documents.router, prefix=settings.api_prefix)
app.include_router(search.router, prefix=settings.api_prefix)
app.include_router(query.router, prefix=settings.api_prefix)
app.include_router(external.router, prefix=settings.api_prefix)

# Mounted last so it only catches requests the routers above didn't handle —
# this is what serves static/index.html at http://localhost:8000/
app.mount("/", StaticFiles(directory="static", html=True), name="static")