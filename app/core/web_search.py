"""
'Google Scholar'-style search across the open web, without a paid Google
Search API. Both of these are free with no required API key:

  - arXiv API: full-text/metadata search over ~2M CS/physics/math/etc.
    preprints. No key needed, no cost, ever.
  - Semantic Scholar Graph API: broader academic index (200M+ papers)
    with citation graph data. Free tier works without a key; requesting
    a free key just raises your rate limit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import requests
from lxml import etree

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass
class ExternalPaperResult:
    source: str          # "arxiv" or "semantic_scholar"
    external_id: str
    title: str
    authors: list[str]
    year: str | None
    abstract: str
    pdf_url: str | None


def parse_arxiv_atom(atom_bytes: bytes) -> list[ExternalPaperResult]:
    root = etree.fromstring(atom_bytes)

    results = []
    for entry in root.findall("atom:entry", ATOM_NS):
        arxiv_id = (entry.findtext("atom:id", namespaces=ATOM_NS) or "").rsplit("/", 1)[-1]
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", namespaces=ATOM_NS) or "").strip()
        summary = re.sub(
            r"\s+", " ", entry.findtext("atom:summary", namespaces=ATOM_NS) or ""
        ).strip()
        authors = [
            a.findtext("atom:name", namespaces=ATOM_NS)
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        published = entry.findtext("atom:published", namespaces=ATOM_NS) or ""
        year = published[:4] if published else None

        pdf_url = None
        for link in entry.findall("atom:link", ATOM_NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href")
                break

        results.append(
            ExternalPaperResult(
                source="arxiv",
                external_id=arxiv_id,
                title=title,
                authors=[a for a in authors if a],
                year=year,
                abstract=summary,
                pdf_url=pdf_url,
            )
        )
    return results


def search_arxiv(query: str, arxiv_api_url: str, max_results: int = 10) -> list[ExternalPaperResult]:
    resp = requests.get(
        arxiv_api_url,
        params={
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return parse_arxiv_atom(resp.content)


def search_semantic_scholar(
    query: str, api_url: str, api_key: str = "", max_results: int = 10
) -> list[ExternalPaperResult]:
    headers = {"x-api-key": api_key} if api_key else {}
    resp = requests.get(
        f"{api_url}/paper/search",
        params={
            "query": query,
            "limit": max_results,
            "fields": "title,abstract,year,authors,externalIds,openAccessPdf",
        },
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()

    results = []
    for paper in data.get("data", []):
        pdf_url = None
        oa = paper.get("openAccessPdf")
        if oa and oa.get("url"):
            pdf_url = oa["url"]

        results.append(
            ExternalPaperResult(
                source="semantic_scholar",
                external_id=paper.get("paperId", ""),
                title=paper.get("title") or "",
                authors=[a.get("name", "") for a in paper.get("authors", []) or []],
                year=str(paper["year"]) if paper.get("year") else None,
                abstract=paper.get("abstract") or "",
                pdf_url=pdf_url,
            )
        )
    return results