import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.routes import documents
from app.config import settings as app_settings
from app.core import parsers, pipeline, vector_store
from app.db.models import Base, Paper
from app.db.session import get_db

DOC = b"# Alpha\n\nZebras graze on the plain.\n"


@pytest.fixture
def ingest(models, settings, db):
    def _ingest(data=DOC, filename="alpha.md"):
        return pipeline.ingest_document_bytes(data, filename, models, settings, db)

    return _ingest


@pytest.fixture
def counts(models, settings, db):
    """How many records each of the three stores holds: (qdrant, bm25, sql)."""

    def _counts():
        qdrant = models.qdrant.count(settings.qdrant_collection).count
        return qdrant, len(models.bm25.chunk_ids), db.query(Paper).count()

    return _counts


def _fail(*_args, **_kwargs):
    raise RuntimeError("disk full")


def test_uploading_the_same_file_twice_indexes_it_once(ingest, counts):
    first = ingest()
    second = ingest(filename="renamed.md")
    assert counts() == (1, 1, 1)
    assert (first["already_indexed"], second["already_indexed"]) == (False, True)
    assert second["doc_id"] == first["doc_id"]
    assert second["num_chunks"] == first["num_chunks"] == 1


@pytest.mark.parametrize("broken_store", ["qdrant", "bm25", "sql"])
def test_failure_in_any_store_leaves_no_trace_and_can_be_retried(
    broken_store, ingest, counts, models, db, monkeypatch
):
    with monkeypatch.context() as patch:
        if broken_store == "qdrant":
            patch.setattr(vector_store, "upsert_chunks", _fail)
        elif broken_store == "bm25":
            patch.setattr(models.bm25, "upsert_chunks", _fail)
        else:
            patch.setattr(db, "commit", _fail)
        with pytest.raises(RuntimeError, match="disk full"):
            ingest()
    assert counts() == (0, 0, 0)

    ingest()
    assert counts() == (1, 1, 1)


def test_failed_cleanup_does_not_hide_the_original_error(ingest, models, monkeypatch):
    def cleanup_fails(*_args):
        raise ConnectionError("qdrant is down")

    monkeypatch.setattr(models.bm25, "upsert_chunks", _fail)
    monkeypatch.setattr(vector_store, "delete_document", cleanup_fails)
    with pytest.raises(RuntimeError, match="disk full"):
        ingest()


def test_failed_ingestion_leaves_other_documents_alone(ingest, counts, models, monkeypatch):
    ingest()
    monkeypatch.setattr(models.bm25, "upsert_chunks", _fail)
    with pytest.raises(RuntimeError):
        ingest(b"# Beta\n\nOther text.", "beta.md")
    assert counts() == (1, 1, 1)


@pytest.mark.parametrize("lost_store", ["qdrant", "bm25"])
def test_uploading_again_repairs_a_lost_index(lost_store, ingest, counts, models, settings):
    # e.g. "docker compose down -v" deletes the Qdrant volume but not ./data
    doc_id = ingest()["doc_id"]
    if lost_store == "qdrant":
        vector_store.delete_document(models.qdrant, settings.qdrant_collection, doc_id)
    else:
        models.bm25.delete_document(doc_id)
    assert ingest()["already_indexed"] is False
    assert counts() == (1, 1, 1)
    assert ingest()["already_indexed"] is True


def test_leftovers_are_removed_when_the_chunk_size_has_changed(ingest, counts, models, settings, monkeypatch):
    text = " ".join(f"Zebra number {i} eats grass." for i in range(100)).encode()
    with monkeypatch.context() as patch:  # a write fails and so does the cleanup
        patch.setattr(models.bm25, "upsert_chunks", _fail)
        patch.setattr(vector_store, "delete_document", _fail)
        with pytest.raises(RuntimeError):
            ingest(text, "z.txt")
    leftovers = counts()[0]

    settings.chunk_size_chars = 2000
    num_chunks = ingest(text, "z.txt")["num_chunks"]
    assert num_chunks < leftovers
    assert counts() == (num_chunks, num_chunks, 1)


def test_simultaneous_uploads_of_one_file_index_it_once(models, settings, tmp_path, monkeypatch):
    # Separate connections, as in the real API, so a file rather than ":memory:".
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    Base.metadata.create_all(engine)
    make_session = sessionmaker(bind=engine)

    # Both threads pass the first duplicate check before either one writes.
    barrier = threading.Barrier(2, timeout=5)
    real_parse = parsers.parse_document

    def parse_together(*args):
        barrier.wait()
        return real_parse(*args)

    monkeypatch.setattr(parsers, "parse_document", parse_together)
    results = []

    def upload():
        with make_session() as session:
            results.append(pipeline.ingest_document_bytes(DOC, "a.md", models, settings, session))

    threads = [threading.Thread(target=upload) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(r["already_indexed"] for r in results) == [False, True]
    assert len(models.bm25.chunk_ids) == 1
    with make_session() as session:
        assert session.query(Paper).count() == 1


def test_download_stops_at_the_size_limit(monkeypatch):
    sent = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            for i in range(100):
                sent.append(i)
                yield b"x" * 10

    monkeypatch.setattr(pipeline.requests, "get", lambda *_args, **_kwargs: FakeResponse())
    with pytest.raises(pipeline.DocumentTooLargeError):
        pipeline._download("https://example.org/big.pdf", max_bytes=25)
    assert len(sent) == 3


# --- HTTP layer ---------------------------------------------------------------
@pytest.fixture
def client(models, db):
    app = FastAPI()
    app.include_router(documents.router)
    app.dependency_overrides[documents.get_models] = lambda: models
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def _upload(client, data, filename):
    return client.post("/documents/upload", files={"file": (filename, data)})


def test_upload_endpoint(client):
    response = _upload(client, DOC, "alpha.md")
    assert response.status_code == 200
    assert response.json()["title"] == "Alpha"
    assert [p["title"] for p in client.get("/documents").json()["papers"]] == ["Alpha"]


@pytest.mark.parametrize(
    ("data", "filename", "status"),
    [
        (b"not really a pdf", "paper.pdf", 415),
        (b"PK\x03\x04", "report.docx", 415),
        (b"", "empty.txt", 422),
    ],
)
def test_bad_uploads_are_rejected(client, data, filename, status):
    assert _upload(client, data, filename).status_code == status


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(app_settings, "max_upload_mb", 1)
    assert _upload(client, b"x" * (1024 * 1024 + 1), "big.txt").status_code == 413


def test_upload_does_not_block_other_requests(client, monkeypatch):
    # Two uploads can only meet at the barrier if they run at the same time.
    barrier = threading.Barrier(2, timeout=5)

    def wait_for_the_other(*_args):
        barrier.wait()
        raise ValueError("both arrived")

    monkeypatch.setattr(pipeline, "ingest_document_bytes", wait_for_the_other)
    statuses = []
    with client:  # share one event loop between the two threads
        threads = [
            threading.Thread(target=lambda: statuses.append(_upload(client, DOC, "a.md").status_code))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert statuses == [422, 422]
