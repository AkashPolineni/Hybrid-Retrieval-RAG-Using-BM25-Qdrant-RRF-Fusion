import os
import threading

import pytest

from app.core.bm25_index import BM25Store


@pytest.fixture
def store(tmp_path):
    store = BM25Store(str(tmp_path / "bm25.pkl"))
    store.upsert_chunks(["a-0000", "b-0000", "c-0000"], ["cats purr", "dogs bark", "fish swim"])
    return store


def test_search_returns_only_chunks_sharing_a_word(store):
    assert store.search("quantum", top_k=3) == []
    assert [cid for cid, _ in store.search("dogs", top_k=3)] == ["b-0000"]


def test_match_is_kept_even_when_bm25_scores_it_zero_or_below(tmp_path):
    # The word is in every chunk, so its BM25Okapi weight is not positive.
    store = BM25Store(str(tmp_path / "bm25.pkl"))
    store.upsert_chunks(["a-0000"], ["cats purr"])
    results = store.search("cats", top_k=5)
    assert [cid for cid, _ in results] == ["a-0000"]
    assert results[0][1] <= 0


def test_index_survives_a_restart(store):
    reloaded = BM25Store(str(store.path))
    assert reloaded.search("fish", top_k=1) == store.search("fish", top_k=1)


def test_failed_save_leaves_memory_and_disk_unchanged(store, monkeypatch):
    def fail(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        store.upsert_chunks(["d-0000"], ["birds sing"])
    assert store.search("birds", top_k=1) == []
    assert BM25Store(str(store.path)).chunk_ids == ["a-0000", "b-0000", "c-0000"]


def test_text_with_no_indexable_words_does_not_crash(tmp_path):
    store = BM25Store(str(tmp_path / "bm25.pkl"))
    store.upsert_chunks(["a-0000"], ["???"])
    assert store.search("anything", top_k=5) == []


def test_delete_only_removes_that_document(store):
    store.upsert_chunks(["ab-0000"], ["cats sleep"])
    store.delete_document("a")
    assert store.count_document("a") == 0
    assert store.count_document("ab") == 1


def test_parallel_upserts_are_all_kept(tmp_path):
    store = BM25Store(str(tmp_path / "bm25.pkl"))
    threads = [
        threading.Thread(target=store.upsert_chunks, args=([f"d{i}-0000"], [f"word{i}"]))
        for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(BM25Store(str(store.path)).chunk_ids) == 20
