from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    authors: list[str]
    num_chunks: int
    num_references: int
    already_indexed: bool = False  # True if this exact file was uploaded before


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    source: str
    section: str
    text: str
    score: float
    cited_refs: list[str]


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1)


class SearchResponse(BaseModel):
    query: str
    results: list[RetrievedChunkOut]


class CitationCheckOut(BaseModel):
    chunk_id: str
    entailment_prob: float
    contradiction_prob: float
    neutral_prob: float


class ClaimOut(BaseModel):
    text: str
    citations: list[str]
    status: str
    citation_checks: list[CitationCheckOut]
    missing_citations: list[str] = []


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    retrieved_context: list[RetrievedChunkOut]
    claims: list[ClaimOut]
    num_supported: int
    num_total: int


class ExternalSearchRequest(BaseModel):
    query: str
    source: str = "both"  # "arxiv" | "semantic_scholar" | "both"
    max_results: int = 10


class ExternalPaperOut(BaseModel):
    source: str
    external_id: str
    title: str
    authors: list[str]
    year: str | None
    abstract: str
    pdf_url: str | None


class ExternalSearchResponse(BaseModel):
    query: str
    results: list[ExternalPaperOut]


class ImportExternalRequest(BaseModel):
    source: str      # "arxiv" | "semantic_scholar"
    external_id: str
    pdf_url: str


class PaperSummary(BaseModel):
    doc_id: str
    title: str
    authors: list[str]
    num_references: int


class PaperListResponse(BaseModel):
    papers: list[PaperSummary]
