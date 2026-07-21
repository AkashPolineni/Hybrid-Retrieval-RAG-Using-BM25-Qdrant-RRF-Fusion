from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.core import pipeline
from app.schemas.schemas import ExternalPaperOut, ExternalSearchRequest, ExternalSearchResponse

router = APIRouter(prefix="/external", tags=["external"])


@router.post("/search", response_model=ExternalSearchResponse)
def external_search(req: ExternalSearchRequest):
    """
    Search the open academic web (arXiv + Semantic Scholar, both free, no
    API key required) for papers you haven't indexed yet. Results include
    a pdf_url where available — pass one to POST /documents/import-external
    to pull it in, parse it with GROBID, and index it.
    """
    results = pipeline.search_external(req.query, req.source, settings, req.max_results)
    return ExternalSearchResponse(
        query=req.query,
        results=[
            ExternalPaperOut(
                source=r.source,
                external_id=r.external_id,
                title=r.title,
                authors=r.authors,
                year=r.year,
                abstract=r.abstract,
                pdf_url=r.pdf_url,
            )
            for r in results
        ],
    )