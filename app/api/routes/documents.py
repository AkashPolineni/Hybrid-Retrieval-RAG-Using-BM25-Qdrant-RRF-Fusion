from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.core import pipeline
from app.core.parsers import UnsupportedDocumentError
from app.core.pdf_parsing import GrobidUnavailableError
from app.db.models import Paper, PaperReference
from app.db.session import get_db
from app.schemas.schemas import ImportExternalRequest, IngestResponse, PaperListResponse, PaperSummary

router = APIRouter(prefix="/documents", tags=["documents"])


def get_models(request: Request) -> pipeline.ModelRegistry:
    return request.app.state.models


@router.get("", response_model=PaperListResponse)
def list_documents(db: Session = Depends(get_db)):
    papers = db.query(Paper).all()
    return PaperListResponse(
        papers=[
            PaperSummary(
                doc_id=p.doc_id,
                title=p.title,
                authors=p.authors or [],
                num_references=db.query(PaperReference).filter_by(doc_id=p.doc_id).count(),
            )
            for p in papers
        ]
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile,
    models: pipeline.ModelRegistry = Depends(get_models),
    db: Session = Depends(get_db),
):
    data = await file.read()
    try:
        result = pipeline.ingest_document_bytes(data, file.filename or "", models, settings, db)
    except GrobidUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except UnsupportedDocumentError as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return IngestResponse(**result)


@router.post("/import-external", response_model=IngestResponse)
def import_external(
    req: ImportExternalRequest,
    models: pipeline.ModelRegistry = Depends(get_models),
    db: Session = Depends(get_db),
):
    """Ingest a paper found via /external/search by fetching its (open-access) PDF."""
    filename = f"{req.source}-{req.external_id}.pdf"
    try:
        result = pipeline.ingest_from_url(
            req.pdf_url, filename, models, settings, db, req.source, req.external_id
        )
    except GrobidUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except UnsupportedDocumentError as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return IngestResponse(**result)
