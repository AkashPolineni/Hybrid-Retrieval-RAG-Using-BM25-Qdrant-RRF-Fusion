from __future__ import annotations

from sqlalchemy import JSON, Column, ForeignKey, String, Text
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    doc_id = Column(String, primary_key=True)
    title = Column(Text, nullable=False)
    authors = Column(JSON, default=list)
    abstract = Column(Text, default="")
    source_filename = Column(String, default="")
    external_source = Column(String, nullable=True)   # "arxiv" / "semantic_scholar" / None (uploaded)
    external_id = Column(String, nullable=True)

    references = relationship("PaperReference", back_populates="paper", cascade="all, delete-orphan")


class PaperReference(Base):
    __tablename__ = "paper_references"

    id = Column(String, primary_key=True)   # f"{doc_id}::{ref_id}"
    doc_id = Column(String, ForeignKey("papers.doc_id"))
    ref_id = Column(String)                 # GROBID's local ref id, e.g. "b3"
    title = Column(Text, default="")
    authors = Column(JSON, default=list)
    year = Column(String, nullable=True)
    doi = Column(String, nullable=True)

    paper = relationship("Paper", back_populates="references")