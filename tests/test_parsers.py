import time
from pathlib import Path

import pytest

from app.config import Settings
from app.core import pdf_parsing, pipeline
from app.core.chunking import build_chunks_from_paper
from app.core.parsers import MarkdownParser, UnsupportedDocumentError, parse_document

FIXTURE_TEI = Path(__file__).parent / "fixtures" / "sample_grobid_tei.xml"

MARKDOWN = b"""Text before any heading.

# Release Handbook

Opening paragraph.

## Rolling back ##

First paragraph.

```bash
# this comment is not a heading
make rollback
```

### Empty section

## Contacts
Ask the on-call engineer.
"""


def _parse(data: bytes, filename: str):
    return parse_document(data, filename, Settings())


def test_markdown_title_and_sections():
    doc = _parse(MARKDOWN, "handbook.md")
    assert doc.title == "Release Handbook"
    assert [s.heading for s in doc.sections] == [
        "Introduction",
        "Release Handbook",
        "Rolling back",
        "Contacts",
    ]
    rollback = doc.sections[2]
    assert rollback.paragraphs[0] == "First paragraph."
    assert "# this comment is not a heading" in rollback.paragraphs[1]


def test_markdown_without_a_level_one_heading_uses_the_filename():
    assert _parse(b"## Only a subsection\n\nText.", "notes.markdown").title == "notes"


def test_plain_text_paragraphs():
    doc = _parse("\ufeffFirst line\nstill first.\r\n\r\nSecond, na\u00efve.".encode(), "my notes.TXT")
    assert doc.title == "my notes"
    assert doc.sections[0].paragraphs == ["First line\nstill first.", "Second, na\u00efve."]


@pytest.mark.parametrize("filename", ["doc.md", "doc.txt"])
def test_text_documents_can_be_chunked(filename):
    chunks = build_chunks_from_paper("doc-x", _parse(MARKDOWN, filename), 800, 150)
    assert any("on-call engineer" in c.text for c in chunks)
    assert all(c.cited_refs == [] for c in chunks)


@pytest.mark.parametrize(
    ("data", "filename"),
    [
        (b"PK\x03\x04", "report.docx"),
        (b"some text", "no_extension"),
        (b"<html>a login page</html>", "paper.pdf"),
        (b"\xff\xfe\x00bad", "notes.txt"),
        (b"abc\x00def", "notes.md"),
    ],
)
def test_wrong_type_or_content_is_rejected(data, filename):
    with pytest.raises(UnsupportedDocumentError):
        _parse(data, filename)


def test_pdfs_still_go_through_grobid(monkeypatch):
    tei = FIXTURE_TEI.read_text(encoding="utf-8")
    monkeypatch.setattr(pdf_parsing, "call_grobid", lambda *_args: tei)
    doc = _parse(b"%PDF-1.7 ...", "paper.pdf")
    assert doc.title == "Attention Is All You Need But Free"
    assert set(doc.references) == {"b0", "b1"}


def test_markdown_document_is_searchable_after_ingestion(models, settings, db):
    pipeline.ingest_document_bytes(MARKDOWN, "handbook.md", models, settings, db)
    best = pipeline.hybrid_search_and_rerank("on-call engineer", models, settings, top_k=1)[0]
    assert (best.source, best.section) == ("Release Handbook", "Contacts")


def test_document_with_no_text_is_rejected(models, settings, db):
    with pytest.raises(ValueError, match="No extractable text"):
        pipeline.ingest_document_bytes(b"  \n\n ", "empty.txt", models, settings, db)


@pytest.mark.parametrize(
    "code",
    [
        "```pip install x```",  # inline code on its own line, not a fence
        "````md\n```\n# not a heading\n```\n````",  # shorter fence inside a longer one
        "```\n```python\n# not a heading\n```",  # a closing fence has no language
    ],
)
def test_headings_after_unusual_code_blocks_are_found(code):
    paper = MarkdownParser().parse(f"# A\n\n{code}\n\n## B\n\ntext\n".encode(), "a.md")
    assert [s.heading for s in paper.sections] == ["A", "B"]


@pytest.mark.parametrize(
    ("line", "heading"),
    [("## Title ##", "Title"), ("## C#", "C#"), ("## Title  ", "Title"), ("## a # b", "a # b")],
)
def test_closing_hashes_are_removed_from_headings(line, heading):
    paper = MarkdownParser().parse(f"{line}\n\ntext\n".encode(), "a.md")
    assert [s.heading for s in paper.sections] == [heading]


def test_long_heading_line_is_parsed_quickly():
    # Used to take several seconds, blocking the whole server.
    line = b"# a" + b" " * 16_000 + b"b"
    start = time.perf_counter()
    MarkdownParser().parse(line + b"\n\ntext\n", "a.md")
    assert time.perf_counter() - start < 1
