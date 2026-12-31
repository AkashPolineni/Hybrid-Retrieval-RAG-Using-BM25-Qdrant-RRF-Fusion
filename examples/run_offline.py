"""
Run the worked use cases in docs/USE_CASES.md, with no Docker, network access
or model downloads:

    python -m examples.run_offline              # all cases
    python -m examples.run_offline contract     # one case

Real code: parsing, chunking, BM25, Qdrant (in-memory mode), rank fusion, the
prompt and reply parsing, and the citation status rules.

Stand-ins: the embedding model, reranker, LLM and NLI model. The LLM's reply
and the NLI verdicts are written by hand in cases.json, so the output shows how
the pipeline handles them. It says nothing about how good the real models are.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.core import generation, pipeline, vector_store
from app.core.bm25_index import BM25Store
from app.core.verification import NLIVerifier
from app.db.models import Base
from tests.fakes import FakeEmbedder, fake_reranker

EXAMPLES = Path(__file__).parent
# Column order of the real NLI model's output, as NLIVerifier reads it.
VERDICTS = ["contradiction", "entailment", "neutral"]
INVENTED_ID = "doc-invented-0000"


def load_cases() -> list[dict]:
    return json.loads((EXAMPLES / "cases.json").read_text(encoding="utf-8"))


class ScriptedNLI:
    """Returns the hand-written verdict for each claim. It does not read the source."""

    def __init__(self, cases: list[dict]):
        self.verdicts = {c["text"]: c["scripted_verdict"] for case in cases for c in case["scripted_reply"]}

    def predict(self, pairs):
        return np.array([[5.0 * (v == self.verdicts[claim]) for v in VERDICTS] for _source, claim in pairs])


def build_models(settings: Settings, cases: list[dict]) -> SimpleNamespace:
    qdrant = QdrantClient(":memory:")
    vector_store.ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dim)
    verifier = NLIVerifier.__new__(NLIVerifier)  # the real status rules around the scripted model
    verifier.model = ScriptedNLI(cases)
    return SimpleNamespace(
        embedder=FakeEmbedder(settings.embedding_dim),
        reranker=fake_reranker(),
        verifier=verifier,
        qdrant=qdrant,
        bm25=BM25Store(settings.bm25_index_path),
        ingest_lock=threading.Lock(),
    )


def scripted_llm(case: dict, chunk_ids: dict[str, str]):
    """Replaces the HTTP call to Ollama. Cases cite "file#heading", and a
    heading that is not in the document becomes an invented chunk id."""
    claims = [
        {"text": c["text"], "citations": [chunk_ids.get(cite, INVENTED_ID) for cite in c["cites"]]}
        for c in case["scripted_reply"]
    ]
    reply = {"message": {"content": json.dumps({"claims": claims})}}
    return lambda *_args, **_kwargs: SimpleNamespace(raise_for_status=lambda: None, json=lambda: reply)


def run_case(case: dict, filenames: dict[str, str], models: SimpleNamespace, settings: Settings) -> str:
    """Answer one case with the real pipeline and return the printed report."""
    ranked = pipeline.run_retrieval(case["question"], models, settings).reranked
    labels = {r.chunk_id: f"{filenames[r.source]}#{r.section}" for r in ranked}
    chunk_ids = {label: chunk_id for chunk_id, label in labels.items()}
    with patch.object(generation.requests, "post", scripted_llm(case, chunk_ids)):
        context, claims, checks = pipeline.answer_query(case["question"], models, settings)

    lines = [f"Question: {case['question']}", "", "Retrieved:"]
    lines += [f"  {rank}. {labels[r.chunk_id]}" for rank, r in enumerate(context, start=1)]
    lines += ["", "Claims:"]
    for claim, check in zip(claims, checks):
        cites = ", ".join(labels.get(c, f"{c} (not retrieved)") for c in claim.citations)
        lines += [f"  {check.status.value}: {claim.text}", f"    cites: {cites or 'nothing'}"]
    return "\n".join(lines)


def run(names: list[str] | None = None) -> dict[str, str]:
    """Index every example document together, then report on the chosen cases."""
    cases = load_cases()
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with tempfile.TemporaryDirectory() as tmp, sessionmaker(bind=engine)() as db:
        # model_construct takes the defaults only, so a .env file or environment
        # variables can't change the documented output.
        settings = Settings.model_construct(bm25_index_path=str(Path(tmp) / "bm25.pkl"))
        models = build_models(settings, cases)
        filenames = {}  # document title -> file name
        for path in sorted(EXAMPLES.glob("*.md")):
            result = pipeline.ingest_document_bytes(path.read_bytes(), path.name, models, settings, db)
            filenames[result["title"]] = path.name
        return {c["name"]: run_case(c, filenames, models, settings) for c in cases if not names or c["name"] in names}


def main() -> None:
    names = [case["name"] for case in load_cases()]
    parser = argparse.ArgumentParser(description="Run the worked use cases offline, with stand-in models.")
    parser.add_argument("case", nargs="*", help=f"any of: {', '.join(names)} (default: all)")
    chosen = parser.parse_args().case
    unknown = set(chosen) - set(names)
    if unknown:
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")

    print("Stand-in models: retrieval ranks by shared words, and the claims and NLI verdicts")
    print("are scripted. None of this is real model output.\n")
    print("\n\n".join(run(chosen).values()))


if __name__ == "__main__":
    main()
