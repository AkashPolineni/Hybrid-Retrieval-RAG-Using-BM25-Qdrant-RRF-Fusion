"""
Build a labelled set from the documents you have indexed:

  1. python -m evals.label pool --questions data/evals/questions.txt
     Writes a spreadsheet with candidate chunks for each question.
  2. Fill in the "relevant" column (y or n) by hand.
  3. python -m evals.label build --reviewer "Your Name"
     Checks the spreadsheet and writes the label file evals.run reads.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from app.config import Settings, settings
from app.core import pipeline, vector_store
from evals.dataset import LabelledQuestion, save_labels

COLUMNS = ["question_id", "question", "relevant", "chunk_id", "source", "section", "text"]


def pool_candidates(
    questions: list[str], models: pipeline.ModelRegistry, settings: Settings, depth: int
) -> list[dict]:
    """
    For each question, collect the top `depth` chunks of every method being
    compared. Judging only one method's results would favour that method.

    Candidates are shuffled so the reviewer can't see which method found a
    chunk or how high it ranked.
    """
    rows = []
    for number, question in enumerate(questions, start=1):
        stages = pipeline.run_retrieval(question, models, settings)
        pooled = set()
        for ranked in stages.rankings().values():
            pooled.update(ranked[:depth])
        chunk_ids = sorted(pooled)
        random.Random(number).shuffle(chunk_ids)
        for chunk in vector_store.fetch_chunks(models.qdrant, settings.qdrant_collection, chunk_ids):
            rows.append(
                {
                    "question_id": f"q{number:03d}",
                    "question": question,
                    "relevant": "",
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "section": chunk["section"],
                    "text": chunk["text"],
                }
            )
    return rows


def labels_from_rows(rows: list[dict], reviewer: str) -> list[LabelledQuestion]:
    """Turn the filled-in spreadsheet into labels, refusing unfinished work."""
    if not reviewer.strip():
        raise ValueError("A reviewer name is required.")
    questions: dict[str, LabelledQuestion] = {}
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        answer = (row["relevant"] or "").strip().lower()
        if answer not in ("y", "n"):
            raise ValueError(f"Row {line}: 'relevant' must be y or n, found '{answer}'")
        question = questions.setdefault(
            row["question_id"],
            LabelledQuestion(row["question_id"], row["question"], [], reviewed_by=reviewer.strip()),
        )
        ids = question.relevant_chunk_ids if answer == "y" else question.irrelevant_chunk_ids
        ids.append(row["chunk_id"].strip())

    unanswered = [q.id for q in questions.values() if not q.relevant_chunk_ids]
    if unanswered:
        # Dropping these silently would hide the questions retrieval did worst on.
        raise ValueError(
            f"No relevant chunk marked for: {', '.join(unanswered)}. If your documents do answer "
            "the question, add a row with the right chunk_id. If they don't, delete its rows."
        )
    return list(questions.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    pool = commands.add_parser("pool", help="write candidate chunks to a spreadsheet")
    pool.add_argument("--questions", type=Path, required=True, help="text file, one question per line")
    pool.add_argument("--sheet", type=Path, default=Path("data/evals/sheet.csv"))
    pool.add_argument("--depth", type=int, default=10, help="chunks taken from each method")

    build = commands.add_parser("build", help="turn the filled-in spreadsheet into labels")
    build.add_argument("--sheet", type=Path, default=Path("data/evals/sheet.csv"))
    build.add_argument("--out", type=Path, default=Path("data/evals/labels.jsonl"))
    build.add_argument("--reviewer", required=True, help="who checked the labels")
    args = parser.parse_args()

    if args.command == "pool":
        if args.sheet.exists():
            parser.error(f"{args.sheet} already exists and may hold your labels. Move it first.")
        questions = [q.strip() for q in args.questions.read_text(encoding="utf-8").splitlines() if q.strip()]
        rows = pool_candidates(questions, pipeline.ModelRegistry(settings), settings, args.depth)
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        # utf-8-sig so Excel recognises the encoding
        with args.sheet.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} candidates for {len(questions)} questions to {args.sheet}")
    else:
        with args.sheet.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        try:
            labels = labels_from_rows(rows, args.reviewer)
        except ValueError as e:
            parser.error(str(e))
        save_labels(args.out, labels)
        print(f"Wrote {len(labels)} labelled questions to {args.out}")


if __name__ == "__main__":
    main()
