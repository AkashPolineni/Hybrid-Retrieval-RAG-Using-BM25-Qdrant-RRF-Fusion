from __future__ import annotations

import requests
from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import settings
from app.core import pipeline
from app.core.verification import VerificationStatus
from app.schemas.schemas import (
    CitationCheckOut,
    ClaimOut,
    QueryRequest,
    QueryResponse,
    RetrievedChunkOut,
)

router = APIRouter(prefix="/query", tags=["query"])


def get_models(request: Request) -> pipeline.ModelRegistry:
    return request.app.state.models


@router.post("", response_model=QueryResponse)
def query(req: QueryRequest, models: pipeline.ModelRegistry = Depends(get_models)):
    try:
        reranked, claims, verifications = pipeline.answer_query(req.question, models, settings)
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Ollama request failed: {e}") from e
    except ValueError as e:  # the model's reply was not usable JSON
        raise HTTPException(status_code=502, detail=str(e)) from e

    context_out = [
        RetrievedChunkOut(
            chunk_id=r.chunk_id,
            source=r.source,
            section=r.section,
            text=r.text,
            score=r.rerank_score,
            cited_refs=r.cited_refs,
        )
        for r in reranked
    ]

    claims_out = []
    for claim, verif in zip(claims, verifications):
        claims_out.append(
            ClaimOut(
                text=claim.text,
                citations=claim.citations,
                status=verif.status.value,
                citation_checks=[
                    CitationCheckOut(
                        chunk_id=c.chunk_id,
                        entailment_prob=c.entailment_prob,
                        contradiction_prob=c.contradiction_prob,
                        neutral_prob=c.neutral_prob,
                    )
                    for c in verif.citation_checks
                ],
                missing_citations=verif.missing_citations,
            )
        )

    num_supported = sum(1 for v in verifications if v.status == VerificationStatus.SUPPORTED)

    return QueryResponse(
        question=req.question,
        retrieved_context=context_out,
        claims=claims_out,
        num_supported=num_supported,
        num_total=len(verifications),
    )
