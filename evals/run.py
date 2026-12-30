"""
Compare BM25, dense, RRF and RRF + reranker on a labelled question set:

  python -m evals.run --labels data/evals/labels.jsonl

It runs the same retrieval code as the API (pipeline.run_retrieval) once per
question and scores the ranking after each stage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from app.config import Settings, settings
from app.core import pipeline, vector_store
from evals.dataset import LabelledQuestion, load_labels
from evals.metrics import ndcg_at_k, recall_at_k, reciprocal_rank_at_k

# Which timed stages each method needs, to add up its latency.
METHOD_STAGES = {
    "BM25": ["bm25"],
    "Dense": ["embed", "dense"],
    "RRF": ["embed", "dense", "bm25", "fuse"],
    "RRF + reranker": ["embed", "dense", "bm25", "fuse", "fetch", "rerank"],
}


@dataclass
class EvalReport:
    num_questions: int
    num_chunks: int
    num_unjudged: int
    scores: dict[str, dict[str, float]]        # method -> metric name -> mean
    stage_ms: dict[str, list[float]]           # stage -> one value per question
    method_ms: dict[str, list[float]]          # method -> one value per question


def _check(labels: list[LabelledQuestion], models, settings: Settings, ks: list[int]) -> None:
    limit = min(settings.bm25_top_k, settings.dense_top_k, settings.fused_top_k)
    if min(ks) < 1 or max(ks) > limit:
        # Beyond this some methods return fewer than k results by construction.
        raise ValueError(f"k must be between 1 and {limit}, the shortest candidate list.")

    wanted = sorted({cid for q in labels for cid in q.relevant_chunk_ids})
    found = {c["chunk_id"] for c in vector_store.fetch_chunks(models.qdrant, settings.qdrant_collection, wanted)}
    missing = [cid for cid in wanted if cid not in found or cid not in models.bm25.texts]
    if missing:
        raise ValueError(
            f"{len(missing)} labelled chunks are not in the index, e.g. {missing[0]}. "
            "Index the same files, with the same chunk settings, as when the labels were made."
        )


def evaluate(labels: list[LabelledQuestion], models, settings: Settings, ks: list[int]) -> EvalReport:
    _check(labels, models, settings, ks)
    pipeline.run_retrieval(labels[0].question, models, settings)  # warm-up, not timed

    per_question: dict[str, dict[str, list[float]]] = {method: {} for method in METHOD_STAGES}
    stage_ms: dict[str, list[float]] = {}
    unjudged = set()

    for item in labels:
        stages = pipeline.run_retrieval(item.question, models, settings)
        relevant = set(item.relevant_chunk_ids)
        judged = relevant | set(item.irrelevant_chunk_ids)

        for method, ranked in stages.rankings().items():
            scores = per_question[method]
            for k in ks:
                scores.setdefault(f"Recall@{k}", []).append(recall_at_k(ranked, relevant, k))
                scores.setdefault(f"MRR@{k}", []).append(reciprocal_rank_at_k(ranked, relevant, k))
                scores.setdefault(f"nDCG@{k}", []).append(ndcg_at_k(ranked, relevant, k))
            unjudged.update((item.id, cid) for cid in ranked[: max(ks)] if cid not in judged)

        for stage, ms in stages.timings_ms.items():
            stage_ms.setdefault(stage, []).append(ms)

    return EvalReport(
        num_questions=len(labels),
        num_chunks=len(models.bm25.chunk_ids),
        num_unjudged=len(unjudged),
        scores={
            method: {name: float(np.mean(values)) for name, values in scores.items()}
            for method, scores in per_question.items()
        },
        stage_ms=stage_ms,
        method_ms={
            method: [sum(parts) for parts in zip(*(stage_ms[s] for s in stages))]
            for method, stages in METHOD_STAGES.items()
        },
    )


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _latency_rows(times: dict[str, list[float]]) -> list[list[str]]:
    return [
        [name, f"{np.mean(ms):.1f}", f"{np.percentile(ms, 50):.1f}", f"{np.percentile(ms, 95):.1f}"]
        for name, ms in times.items()
    ]


def render_markdown(report: EvalReport, settings: Settings, labels_path: str) -> str:
    metrics = list(next(iter(report.scores.values())))
    quality = [[method, *(f"{scores[m]:.3f}" for m in metrics)] for method, scores in report.scores.items()]
    latency_header = ["mean ms", "p50 ms", "p95 ms"]
    return "\n\n".join(
        [
            "# Retrieval evaluation",
            f"Run on {date.today().isoformat()}: {report.num_questions} questions from `{labels_path}`, "
            f"{report.num_chunks} chunks indexed.",
            f"Embedding `{settings.embedding_model}`, reranker `{settings.reranker_model}`, "
            f"chunk size {settings.chunk_size_chars}/{settings.chunk_overlap_chars} chars, "
            f"RRF k={settings.rrf_k}, candidates: BM25 {settings.bm25_top_k}, dense {settings.dense_top_k}, "
            f"fused {settings.fused_top_k}.",
            "## Quality",
            _table(["Method", *metrics], quality),
            f"Results in the top k that no one has judged: {report.num_unjudged}. They count as not relevant.",
            "## Latency per method",
            _table(["Method", *latency_header], _latency_rows(report.method_ms)),
            "## Latency per stage",
            _table(["Stage", *latency_header], _latency_rows(report.stage_ms)),
        ]
    ) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data/evals/labels.jsonl"))
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--out", type=Path, default=Path("data/evals/results.md"))
    args = parser.parse_args()

    try:
        labels = load_labels(args.labels)
        report = evaluate(labels, pipeline.ModelRegistry(settings), settings, args.k)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    markdown = render_markdown(report, settings, str(args.labels))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
