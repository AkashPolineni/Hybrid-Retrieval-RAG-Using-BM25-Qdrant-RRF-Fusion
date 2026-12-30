"""
Turn a ParsedPaper (from pdf_parsing.py) into overlapping chunks, carrying
section headings and cited-reference ids as metadata on each chunk. This
is what lets a chunk say "I'm from the Methods section of paper X, and I
cite references b3 and b7" — useful both for display and for later
citation-graph features.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field

from app.core.pdf_parsing import ParsedPaper, Section


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str            # paper title, for display
    section: str
    text: str
    position: int
    cited_refs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "section": self.section,
            "text": self.text,
            "position": self.position,
            "cited_refs": self.cited_refs,
        }


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])", text)
    return [p.strip() for p in parts if p.strip()]


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Break a "sentence" that can't fit in one chunk (tables, code, text with
    no punctuation) at word boundaries."""
    return textwrap.wrap(sentence, max_chars, break_on_hyphens=False)


def chunk_section(
    heading: str,
    paragraphs: list[str],
    paragraph_refs: list[list[str]],
    chunk_size_chars: int,
    overlap_chars: int,
) -> list[tuple[str, list[str]]]:
    """
    Pack paragraphs (each with its own cited-ref list) into chunks of at most
    chunk_size_chars.
    Returns [(chunk_text, union_of_cited_refs_in_that_chunk), ...].

    Refs are known per paragraph, not per sentence, so every chunk holding any
    part of a paragraph gets all of that paragraph's refs.
    """
    chunks: list[tuple[str, list[str]]] = []
    # Each sentence keeps its paragraph's refs, so refs always follow the text,
    # including the sentences repeated as overlap in the next chunk.
    current: list[tuple[str, list[str]]] = []
    current_len = 0

    def flush():
        if current:
            refs = {ref for _, sentence_refs in current for ref in sentence_refs}
            chunks.append((" ".join(s for s, _ in current), sorted(refs)))

    for para, refs in zip(paragraphs, paragraph_refs, strict=True):
        sentences = [
            piece
            for sent in _split_sentences(para)
            for piece in _split_long_sentence(sent, chunk_size_chars)
        ]
        for sent in sentences:
            if current_len + len(sent) > chunk_size_chars and current:
                flush()
                # overlap: carry the tail forward
                overlap_len = 0
                back = []
                for item in reversed(current):
                    if overlap_len >= overlap_chars:
                        break
                    back.insert(0, item)
                    overlap_len += len(item[0]) + 1
                # ...but never so much that the new sentence no longer fits
                while back and overlap_len + len(sent) > chunk_size_chars:
                    dropped, _ = back.pop(0)
                    overlap_len -= len(dropped) + 1
                current = back
                current_len = overlap_len
            current.append((sent, refs))
            current_len += len(sent) + 1

    flush()
    return chunks


def build_chunks_from_paper(
    doc_id: str,
    paper: ParsedPaper,
    chunk_size_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    pos = 0

    # Treat the abstract as its own pseudo-section so it's always retrievable.
    sections = list(paper.sections)
    if paper.abstract:
        abstract_section = Section(heading="Abstract", paragraphs=[paper.abstract], cited_refs=[[]])
        sections = [abstract_section] + sections

    for section in sections:
        piece_list = chunk_section(
            section.heading,
            section.paragraphs,
            section.cited_refs,
            chunk_size_chars,
            overlap_chars,
        )
        for text, refs in piece_list:
            all_chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-{pos:04d}",
                    doc_id=doc_id,
                    source=paper.title,
                    section=section.heading,
                    text=text,
                    position=pos,
                    cited_refs=refs,
                )
            )
            pos += 1

    return all_chunks
