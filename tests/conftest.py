from __future__ import annotations

import os
import threading
from types import SimpleNamespace

# Must be set before app.db.session is imported: it creates the SQLite
# directory at import time, and tests shouldn't touch the real ./data.
os.environ["DATABASE_URL"] = "sqlite://"

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.core import vector_store
from app.core.bm25_index import BM25Store
from app.db.models import Base
from tests.fakes import FakeEmbedder, fake_reranker


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(bm25_index_path=str(tmp_path / "bm25.pkl"))


@pytest.fixture
def models(settings):
    """Same attributes as pipeline.ModelRegistry, with fake models and
    Qdrant's own in-memory mode instead of a running server."""
    qdrant = QdrantClient(":memory:")
    vector_store.ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    return SimpleNamespace(
        embedder=FakeEmbedder(settings.embedding_dim),
        reranker=fake_reranker(),
        qdrant=qdrant,
        bm25=BM25Store(settings.bm25_index_path),
        ingest_lock=threading.Lock(),
    )


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()
