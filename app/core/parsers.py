"""
Document parsers: one small class per file type, all producing the same
ParsedPaper structure, so chunking, indexing and retrieval don't know or care
what kind of file the text came from.

To support a new file type, write a class with `extensions` and `parse`, and
add it to get_parsers().
"""
from __future__ import annotations

import re
from pathlib import PurePath
from typing import Protocol

from app.config import Settings
from app.core import pdf_parsing
from app.core.pdf_parsing import ParsedPaper, Section


class UnsupportedDocumentError(ValueError):
    """The file type is not supported, or the content doesn't match it."""


class DocumentParser(Protocol):
    extensions: tuple[str, ...]

    def parse(self, data: bytes, filename: str) -> ParsedPaper: ...


class GrobidPdfParser:
    """Academic PDFs: sections, bibliography and in-text citations."""

    extensions = (".pdf",)

    def __init__(self, grobid_url: str, timeout_s: int):
        self.grobid_url = grobid_url
        self.timeout_s = timeout_s

    def parse(self, data: bytes, filename: str) -> ParsedPaper:
        # The PDF header may be preceded by a few junk bytes, so readers look
        # for it in the first 1024 bytes rather than at position 0.
        if b"%PDF-" not in data[:1024]:
            raise UnsupportedDocumentError(f"{filename} is not a PDF file.")
        return pdf_parsing.parse_pdf(data, filename, self.grobid_url, self.timeout_s)


class PlainTextParser:
    """Plain text: one section, with paragraphs separated by blank lines."""

    extensions = (".txt",)

    def parse(self, data: bytes, filename: str) -> ParsedPaper:
        text = _decode(data, filename)
        return _build_document(PurePath(filename).stem, [("Text", _split_paragraphs(text))])


class MarkdownParser:
    """Markdown: every "# Heading" line starts a new section. The first
    level-1 heading is used as the document title."""

    extensions = (".md", ".markdown")

    _heading = re.compile(r"^ {0,3}(#{1,6})\s+(\S.*)$")
    # Group 1 is the marker, group 2 the rest of the line. "```code```" on one
    # line is inline code, so nothing after a ``` marker may contain a backtick.
    _fence = re.compile(r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)$")

    def parse(self, data: bytes, filename: str) -> ParsedPaper:
        title = None
        sections: list[tuple[str, list[str]]] = []
        heading, lines = "Introduction", []
        open_fence = None

        for line in _decode(data, filename).splitlines():
            fence = self._fence.match(line)
            if fence and open_fence is None:
                open_fence = fence.group(1)
            elif fence and fence.group(1).startswith(open_fence) and not fence.group(2).strip():
                open_fence = None

            # "# comment" inside a code block is not a heading
            match = self._heading.match(line) if open_fence is None else None
            if match is None:
                lines.append(line)
                continue

            sections.append((heading, _split_paragraphs("\n".join(lines))))
            heading, lines = _strip_closing_hashes(match.group(2)), []
            if title is None and len(match.group(1)) == 1:
                title = heading
        sections.append((heading, _split_paragraphs("\n".join(lines))))

        return _build_document(title or PurePath(filename).stem, sections)


def _strip_closing_hashes(heading: str) -> str:
    """"Title ##" -> "Title", but "C#" stays. Plain string code, because a
    regex for this took seconds on one long line full of spaces."""
    heading = heading.rstrip()
    title = heading.rstrip("#")
    return title.rstrip() if title and title[-1].isspace() else heading


def _decode(data: bytes, filename: str) -> str:
    try:
        text = data.decode("utf-8-sig")  # -sig also strips a byte order mark
    except UnicodeDecodeError as e:
        raise UnsupportedDocumentError(f"{filename} is not UTF-8 text.") from e
    if "\x00" in text:
        raise UnsupportedDocumentError(f"{filename} looks like a binary file, not text.")
    return text


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\r?\n\s*\n", text) if p.strip()]


def _build_document(title: str, sections: list[tuple[str, list[str]]]) -> ParsedPaper:
    """Text files carry no author, abstract or bibliography data."""
    return ParsedPaper(
        title=title or "(untitled)",
        authors=[],
        abstract="",
        sections=[
            Section(heading=heading, paragraphs=paragraphs, cited_refs=[[] for _ in paragraphs])
            for heading, paragraphs in sections
            if paragraphs
        ],
        references={},
    )


def get_parsers(settings: Settings) -> list[DocumentParser]:
    return [
        GrobidPdfParser(settings.grobid_url, settings.grobid_timeout_s),
        PlainTextParser(),
        MarkdownParser(),
    ]


def parse_document(data: bytes, filename: str, settings: Settings) -> ParsedPaper:
    """Pick the parser by file extension and run it."""
    parsers = get_parsers(settings)
    extension = PurePath(filename).suffix.lower()
    for parser in parsers:
        if extension in parser.extensions:
            return parser.parse(data, filename)
    supported = ", ".join(ext for parser in parsers for ext in parser.extensions)
    raise UnsupportedDocumentError(f"Unsupported file type '{extension}'. Supported: {supported}")
