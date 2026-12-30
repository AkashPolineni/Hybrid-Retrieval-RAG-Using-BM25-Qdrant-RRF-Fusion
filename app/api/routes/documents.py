from __future__ import annotations

from contextlib import contextmanager

import requests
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


@contextmanager
def _ingest_errors_as_http():
    """One mapping from ingestion errors to status codes, for both endpoints."""
    try:
        yield
    except GrobidUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Could not download the file: {e}") from e
    except UnsupportedDocumentError as e:
        raise HTTPException(status_code=415, detail=str(e)) from e
    except pipeline.DocumentTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


# A plain "def", so FastAPI runs it in a worker thread: parsing and embedding
# block for a long time and would otherwise freeze every other request.
@router.post("/upload", response_model=IngestResponse)
def upload_document(
    file: UploadFile,
    models: pipeline.ModelRegistry = Depends(get_models),
    db: Session = Depends(get_db),
):
    """Upload and index a document (.pdf, .txt, .md or .markdown)."""
    max_bytes = settings.max_upload_mb * 1024 * 1024
    with _ingest_errors_as_http():
        # One byte past the limit is enough to know the file is too large.
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise pipeline.DocumentTooLargeError(f"File is larger than {settings.max_upload_mb} MB.")
        result = pipeline.ingest_document_bytes(data, file.filename or "", models, settings, db)
    return IngestResponse(**result)


@router.post("/import-external", response_model=IngestResponse)
def import_external(
    req: ImportExternalRequest,
    models: pipeline.ModelRegistry = Depends(get_models),
    db: Session = Depends(get_db),
):
    """Ingest a paper found via /external/search by fetching its (open-access) PDF."""
    filename = f"{req.source}-{req.external_id}.pdf"
    with _ingest_errors_as_http():
        result = pipeline.ingest_from_url(
            req.pdf_url, filename, models, settings, db, req.source, req.external_id
        )
    return IngestResponse(**result)
