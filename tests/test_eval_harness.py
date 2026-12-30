"""
Runs the evaluation harness end to end on an invented toy corpus with fake
models. This checks the plumbing only: the scores it produces say nothing about
retrieval quality, so no score is asserted or reported.
"""
import json
from pathlib import Path

import pytest

from app.core import pipeline
from app.core.fusion import FusedResult
from app.core.reranker import RerankedChunk
from evals import run
from evals.dataset import LabelledQuestion, load_labels, save_labels
from evals.label import labels_from_rows, pool_candidates

TOY = Path(__file__).parent / "fixtures" / "toy_eval"


@pytest.fixture
def labels():
    return load_labels(TOY / "labels.jsonl", allow_unreviewed=True)


@pytest.fixture
def indexed(models, settings, db):
    corpus = json.loads((TOY / "corpus.json").read_text(encoding="utf-8"))
    for filename, text in corpus.items():
        pipeline.ingest_document_bytes(text.encode(), filename, models, settings, db)
    return models


def test_harness_runs_every_method_and_stage(indexed, settings, labels):
    report = run.evaluate(labels, indexed, settings, ks=[1, 3])
    assert list(report.scores) == ["BM25", "Dense", "RRF", "RRF + reranker"]
    assert set(report.scores["RRF"]) == {"Recall@1", "MRR@1", "nDCG@1", "Recall@3", "MRR@3", "nDCG@3"}
    assert all(len(ms) == len(labels) for ms in report.method_ms.values())

    markdown = run.render_markdown(report, settings, "toy")
    assert "| Method | Recall@1 |" in markdown
    assert "| rerank |" in markdown


def test_scores_and_latency_are_averaged_per_method(models, settings, monkeypatch):
    # Fixed rankings, so each number can be checked by hand.
    def chunk(chunk_id):
        return RerankedChunk(chunk_id, "", "", "", [], 0.0)

    rankings = {
        "first": pipeline.RetrievalStages(
            bm25=[("x", 1.0), ("a", 0.5)],
            dense=[("a", 1.0)],
            fused=[FusedResult("a", 1.0), FusedResult("x", 0.5)],
            reranked=[chunk("a"), chunk("x")],
            timings_ms={"embed": 1, "dense": 2, "bm25": 4, "fuse": 8, "fetch": 16, "rerank": 32},
        ),
        "second": pipeline.RetrievalStages(
            bm25=[],
            dense=[("b", 1.0)],
            fused=[FusedResult("b", 1.0)],
            reranked=[chunk("b")],
            timings_ms={"embed": 3, "dense": 2, "bm25": 4, "fuse": 8, "fetch": 16, "rerank": 32},
        ),
    }
    monkeypatch.setattr(run.pipeline, "run_retrieval", lambda question, *_args: rankings[question])
    monkeypatch.setattr(run, "_check", lambda *_args: None)
    labels = [
        LabelledQuestion("1", "first", ["a"], irrelevant_chunk_ids=[]),
        LabelledQuestion("2", "second", ["b"]),
    ]
    report = run.evaluate(labels, models, settings, ks=[2])

    assert report.scores["BM25"]["MRR@2"] == pytest.approx(0.25)  # (1/2 + 0) / 2
    assert report.scores["BM25"]["Recall@2"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert report.scores["Dense"]["MRR@2"] == 1
    assert report.method_ms == {
        "BM25": [4, 4],
        "Dense": [3, 5],
        "RRF": [15, 17],
        "RRF + reranker": [63, 65],
    }
    assert report.num_unjudged == 1  # "x" for the first question, counted once


def test_labels_missing_from_the_index_are_an_error(indexed, settings):
    stale = [LabelledQuestion("1", "anything", ["doc-gone-0000"])]
    with pytest.raises(ValueError, match="not in the index"):
        run.evaluate(stale, indexed, settings, ks=[5])


def test_k_beyond_the_candidate_lists_is_an_error(indexed, settings, labels):
    with pytest.raises(ValueError, match="between 1 and 15"):
        run.evaluate(labels, indexed, settings, ks=[5, 20])


# --- Label files ----------------------------------------------------------------
def test_labels_without_a_reviewer_are_refused():
    with pytest.raises(ValueError, match="checked by a person"):
        load_labels(TOY / "labels.jsonl")


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        '{"id": "1", "question": "q"}',
        '{"id": "1", "question": "q", "relevant_chunk_ids": [], "reviewed_by": "me"}',
    ],
)
def test_malformed_label_lines_are_refused(tmp_path, line):
    path = tmp_path / "labels.jsonl"
    path.write_text(line)
    with pytest.raises(ValueError, match="line 1"):
        load_labels(path)


def test_pool_holds_every_methods_top_results(indexed, settings):
    question = "What is the sourdough starter fed with?"
    rows = pool_candidates([question], indexed, settings, depth=2)
    pooled = {row["chunk_id"] for row in rows}
    for ranked in pipeline.run_retrieval(question, indexed, settings).rankings().values():
        assert set(ranked[:2]) <= pooled
    assert len(rows) == len(pooled)
    assert all(row["relevant"] == "" for row in rows)  # left for a person to fill in


def _row(question_id, chunk_id, relevant):
    return {"question_id": question_id, "question": "q?", "relevant": relevant, "chunk_id": chunk_id}


def test_filled_in_sheet_round_trips(tmp_path):
    labels = labels_from_rows([_row("q1", "a", "Y"), _row("q1", "b", "n")], reviewer="Sam")
    path = tmp_path / "out" / "labels.jsonl"
    save_labels(path, labels)
    assert load_labels(path) == [LabelledQuestion("q1", "q?", ["a"], ["b"], "Sam")]


@pytest.mark.parametrize(
    ("rows", "reviewer", "message"),
    [
        ([_row("q1", "a", "y"), _row("q1", "b", "")], "Sam", "Row 3"),
        ([_row("q1", "a", "n")], "Sam", "No relevant chunk marked for: q1"),
        ([_row("q1", "a", "y")], " ", "reviewer"),
    ],
)
def test_unfinished_sheets_are_refused(rows, reviewer, message):
    with pytest.raises(ValueError, match=message):
        labels_from_rows(rows, reviewer)
