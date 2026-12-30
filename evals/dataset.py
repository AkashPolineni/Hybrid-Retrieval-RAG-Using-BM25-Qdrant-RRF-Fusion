"""Reads and writes the labelled question file (format: evals/README.md)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class LabelledQuestion:
    id: str
    question: str
    relevant_chunk_ids: list[str]
    # Chunks a human looked at and rejected. Optional; used to count results
    # that nobody has judged yet.
    irrelevant_chunk_ids: list[str] = field(default_factory=list)
    reviewed_by: str = ""


def load_labels(path: Path, allow_unreviewed: bool = False) -> list[LabelledQuestion]:
    """allow_unreviewed exists for the toy fixture in the tests only."""
    questions: list[LabelledQuestion] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}, line {number}"
        try:
            question = LabelledQuestion(**json.loads(line))
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"{where}: {e}") from e
        if not question.relevant_chunk_ids:
            raise ValueError(f"{where}: relevant_chunk_ids is empty")
        if question.id in seen:
            raise ValueError(f"{where}: duplicate id {question.id}")
        if not question.reviewed_by and not allow_unreviewed:
            raise ValueError(f"{where}: reviewed_by is empty. Labels must be checked by a person.")
        seen.add(question.id)
        questions.append(question)
    if not questions:
        raise ValueError(f"{path} contains no questions")
    return questions


def save_labels(path: Path, questions: list[LabelledQuestion]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(q), ensure_ascii=False) for q in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
