"""
GROBID (github.com/kermitt2/grobid) is a free, open-source ML system
purpose-built for parsing academic PDFs — it's what Semantic Scholar's own
pipeline was built on. Unlike a generic PDF-to-text extractor, it
understands paper structure: it separates title/authors/abstract from
body sections, and — critically for this project — it resolves in-text
citation markers ("... as shown by Smith et al. [12] ...") to structured
bibliography entries, so we can carry citation metadata through the whole
pipeline instead of just dumping raw text.

We run GROBID as its own free Docker container (see docker-compose.yml)
and talk to it over its REST API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import requests
from lxml import etree

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


@dataclass
class Reference:
    ref_id: str          # e.g. "b0", used to match in-text citation markers
    title: str
    authors: list[str]
    year: str | None
    doi: str | None


@dataclass
class Section:
    heading: str
    paragraphs: list[str]
    # cited_refs[i] = set of ref_ids cited within paragraphs[i]
    cited_refs: list[list[str]] = field(default_factory=list)


@dataclass
class ParsedPaper:
    title: str
    authors: list[str]
    abstract: str
    sections: list[Section]
    references: dict[str, Reference]  # ref_id -> Reference


class GrobidUnavailableError(RuntimeError):
    pass


def call_grobid(pdf_bytes: bytes, filename: str, grobid_url: str, timeout_s: int) -> str:
    """POST a PDF to GROBID's processFulltextDocument endpoint, return raw TEI XML."""
    try:
        resp = requests.post(
            f"{grobid_url}/api/processFulltextDocument",
            files={"input": (filename, pdf_bytes, "application/pdf")},
            data={
                "consolidateCitations": "0",  # set to "1" to resolve DOIs via CrossRef (slower, still free)
                "includeRawCitations": "0",
                "teiCoordinates": "",
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        return resp.text
    except requests.exceptions.RequestException as e:
        raise GrobidUnavailableError(
            f"Could not reach GROBID at {grobid_url}. Is the grobid container running? ({e})"
        ) from e


def _text(el) -> str:
    return " ".join(el.itertext()).strip() if el is not None else ""


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_references(root) -> dict[str, Reference]:
    refs: dict[str, Reference] = {}
    for bibl in root.findall(".//tei:back//tei:listBibl/tei:biblStruct", TEI_NS):
        xml_id = bibl.get("{http://www.w3.org/XML/1998/namespace}id")
        if not xml_id:
            continue
        title_el = bibl.find(".//tei:analytic/tei:title", TEI_NS)
        if title_el is None:
            title_el = bibl.find(".//tei:monogr/tei:title", TEI_NS)
        title = _clean(_text(title_el)) or "(untitled)"

        authors = []
        for author in bibl.findall(".//tei:analytic/tei:author/tei:persName", TEI_NS):
            forename = _text(author.find("tei:forename", TEI_NS))
            surname = _text(author.find("tei:surname", TEI_NS))
            name = _clean(f"{forename} {surname}")
            if name:
                authors.append(name)

        year_el = bibl.find(".//tei:imprint/tei:date", TEI_NS)
        year = year_el.get("when") if year_el is not None else None
        if year:
            year = year[:4]

        doi_el = bibl.find(".//tei:idno[@type='DOI']", TEI_NS)
        doi = _clean(_text(doi_el)) or None

        refs[xml_id] = Reference(ref_id=xml_id, title=title, authors=authors, year=year, doi=doi)
    return refs


def _parse_paragraph(p_el) -> tuple[str, list[str]]:
    """Return (plain_text, [ref_ids cited in this paragraph])."""
    cited: list[str] = []
    for ref in p_el.findall(".//tei:ref[@type='bibr']", TEI_NS):
        target = ref.get("target", "")
        if target.startswith("#"):
            cited.append(target[1:])
    text = _clean(_text(p_el))
    return text, cited


def _parse_sections(root) -> list[Section]:
    sections: list[Section] = []
    for div in root.findall(".//tei:text/tei:body/tei:div", TEI_NS):
        head_el = div.find("tei:head", TEI_NS)
        heading = _clean(_text(head_el)) if head_el is not None else "(untitled section)"

        paragraphs, cited_refs = [], []
        for p in div.findall("tei:p", TEI_NS):
            text, cited = _parse_paragraph(p)
            if text:
                paragraphs.append(text)
                cited_refs.append(cited)

        if paragraphs:
            sections.append(Section(heading=heading, paragraphs=paragraphs, cited_refs=cited_refs))
    return sections


def parse_tei_xml(tei_xml: str) -> ParsedPaper:
    root = etree.fromstring(tei_xml.encode("utf-8"))

    title_el = root.find(".//tei:teiHeader//tei:titleStmt/tei:title", TEI_NS)
    title = _clean(_text(title_el)) or "(untitled)"

    authors = []
    for author in root.findall(".//tei:teiHeader//tei:sourceDesc//tei:author/tei:persName", TEI_NS):
        forename = _text(author.find("tei:forename", TEI_NS))
        surname = _text(author.find("tei:surname", TEI_NS))
        name = _clean(f"{forename} {surname}")
        if name:
            authors.append(name)

    abstract_el = root.find(".//tei:teiHeader//tei:abstract", TEI_NS)
    abstract = _clean(_text(abstract_el))

    sections = _parse_sections(root)
    references = _parse_references(root)

    return ParsedPaper(
        title=title, authors=authors, abstract=abstract, sections=sections, references=references
    )


def parse_pdf(pdf_bytes: bytes, filename: str, grobid_url: str, timeout_s: int) -> ParsedPaper:
    tei_xml = call_grobid(pdf_bytes, filename, grobid_url, timeout_s)
    return parse_tei_xml(tei_xml)