import pytest

from app.core import embeddings, pipeline, vector_store


def _index(models, settings, texts: dict[str, str]) -> None:
    ids = list(texts)
    payloads = [{"doc_id": i.rsplit("-", 1)[0], "source": "T", "text": texts[i]} for i in ids]
    vectors = embeddings.embed_texts(models.embedder, list(texts.values()))
    vector_store.upsert_chunks(models.qdrant, settings.qdrant_collection, ids, vectors, payloads)
    models.bm25.upsert_chunks(ids, list(texts.values()))


@pytest.fixture
def indexed(models, settings):
    _index(models, settings, {f"doc-{i:04d}": f"shared topic number{i}" for i in range(12)})
    return models


def test_candidates_are_fetched_in_one_qdrant_call(indexed, settings, monkeypatch):
    calls = []
    real_retrieve = indexed.qdrant.retrieve

    def counting_retrieve(**kwargs):
        calls.append(len(kwargs["ids"]))
        return real_retrieve(**kwargs)

    monkeypatch.setattr(indexed.qdrant, "retrieve", counting_retrieve)
    pipeline.hybrid_search_and_rerank("shared topic", indexed, settings, top_k=5)
    assert calls == [12]


def test_fetch_chunks_restores_order_and_skips_unknown_ids(indexed, settings, monkeypatch):
    real_retrieve = indexed.qdrant.retrieve
    monkeypatch.setattr(
        indexed.qdrant, "retrieve", lambda **kwargs: list(reversed(real_retrieve(**kwargs)))
    )
    wanted = ["doc-0007", "doc-0002", "doc-9999", "doc-0005"]
    chunks = vector_store.fetch_chunks(indexed.qdrant, settings.qdrant_collection, wanted)
    assert [c["chunk_id"] for c in chunks] == ["doc-0007", "doc-0002", "doc-0005"]


def test_top_k_above_the_default_is_honoured(indexed, settings):
    # Used to be silently capped at rerank_top_k (5).
    results = pipeline.hybrid_search_and_rerank("shared topic", indexed, settings, top_k=10)
    assert len(results) == 10


def test_stages_and_timings_are_reported(indexed, settings):
    stages = pipeline.run_retrieval("number3", indexed, settings)
    assert [cid for cid, _ in stages.bm25] == ["doc-0003"]
    assert stages.reranked[0].chunk_id == "doc-0003"
    assert set(stages.timings_ms) == {"embed", "dense", "bm25", "fuse", "fetch", "rerank"}


def test_search_on_an_empty_index_returns_nothing(models, settings):
    assert pipeline.hybrid_search_and_rerank("anything", models, settings, top_k=5) == []


def test_large_documents_are_sent_to_qdrant_in_batches(models, settings, monkeypatch):
    # One request for a 2-3 MB text file would exceed Qdrant's 32 MB limit.
    sizes = []
    real_upsert = models.qdrant.upsert

    def recording_upsert(**kwargs):
        sizes.append(len(kwargs["points"]))
        return real_upsert(**kwargs)

    monkeypatch.setattr(models.qdrant, "upsert", recording_upsert)
    _index(models, settings, {f"doc-{i:04d}": f"text {i}" for i in range(600)})
    assert sizes == [256, 256, 88]
    assert models.qdrant.count(settings.qdrant_collection).count == 600
