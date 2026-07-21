from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.config import settings
from app.core import pipeline
from app.schemas.schemas import RetrievedChunkOut, SearchRequest, SearchResponse

router = APIRouter(prefix="/search", tags=["search"])


def get_models(request: Request) -> pipeline.ModelRegistry:
    return request.app.state.models


@router.post("/hybrid", response_model=SearchResponse)
def hybrid_search(req: SearchRequest, models: pipeline.ModelRegistry = Depends(get_models)):
    reranked = pipeline.hybrid_search_and_rerank(req.query, models, settings, req.top_k)
    results = [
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
    return SearchResponse(query=req.query, results=results)