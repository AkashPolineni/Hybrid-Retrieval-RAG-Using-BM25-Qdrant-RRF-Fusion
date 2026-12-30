"""Citation verification via a local NLI cross-encoder."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class VerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    NO_CITATION = "NO_CITATION"
    CITATION_NOT_FOUND = "CITATION_NOT_FOUND"


@dataclass
class CitationCheck:
    chunk_id: str
    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float


@dataclass
class ClaimVerification:
    claim_text: str
    status: VerificationStatus
    citation_checks: list[CitationCheck] = field(default_factory=list)
    # cited chunk_ids that were not among the retrieved chunks
    missing_citations: list[str] = field(default_factory=list)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class NLIVerifier:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # lazy: see embeddings.get_embedder

        self.model = CrossEncoder(model_name)

    def _predict_probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        logits = self.model.predict(pairs)
        return _softmax(np.array(logits))

    def verify_claims(
        self,
        claims: list,
        chunk_lookup: dict[str, str],
        entailment_threshold: float,
        contradiction_threshold: float,
    ) -> list[ClaimVerification]:
        pair_index: list[tuple[int, str]] = []
        pairs: list[tuple[str, str]] = []

        for ci, claim in enumerate(claims):
            for chunk_id in claim.citations:
                if chunk_id in chunk_lookup:
                    pairs.append((chunk_lookup[chunk_id], claim.text))
                    pair_index.append((ci, chunk_id))

        probs = self._predict_probs(pairs) if pairs else np.zeros((0, 3))

        checks_by_claim: dict[int, list[CitationCheck]] = {i: [] for i in range(len(claims))}
        for (ci, chunk_id), prob_row in zip(pair_index, probs):
            contradiction, entailment, neutral = prob_row
            checks_by_claim[ci].append(
                CitationCheck(
                    chunk_id=chunk_id,
                    entailment_prob=float(entailment),
                    contradiction_prob=float(contradiction),
                    neutral_prob=float(neutral),
                )
            )

        results: list[ClaimVerification] = []
        for ci, claim in enumerate(claims):
            if not claim.citations:
                results.append(
                    ClaimVerification(claim_text=claim.text, status=VerificationStatus.NO_CITATION)
                )
                continue

            checks = checks_by_claim[ci]
            missing = [cid for cid in claim.citations if cid not in chunk_lookup]
            if not checks:
                results.append(
                    ClaimVerification(
                        claim_text=claim.text,
                        status=VerificationStatus.CITATION_NOT_FOUND,
                        missing_citations=missing,
                    )
                )
                continue

            best = max(checks, key=lambda c: c.entailment_prob)
            worst_contradiction = max(c.contradiction_prob for c in checks)

            if worst_contradiction >= contradiction_threshold:
                status = VerificationStatus.CONTRADICTED
            elif missing:
                # One good citation must not hide an invented one.
                status = VerificationStatus.CITATION_NOT_FOUND
            elif best.entailment_prob >= entailment_threshold:
                status = VerificationStatus.SUPPORTED
            else:
                status = VerificationStatus.UNSUPPORTED

            results.append(
                ClaimVerification(
                    claim_text=claim.text,
                    status=status,
                    citation_checks=checks,
                    missing_citations=missing,
                )
            )

        return results
