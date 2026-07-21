"""
Tests for pieces that don't require live services (GROBID/Qdrant/Ollama):
TEI XML parsing, section-aware chunking, RRF fusion, and generation JSON
parsing.

Run with: python -m pytest tests/test_offline_logic.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.chunking import build_chunks_from_paper, chunk_section
from app.core.fusion import reciprocal_rank_fusion
from app.core.generation import _extract_json
from app.core.pdf_parsing import parse_tei_xml
from app.core.web_search import parse_arxiv_atom

FIXTURE_TEI = (Path(__file__).parent / "fixtures" / "sample_grobid_tei.xml").read_text()
FIXTURE_ARXIV = (Path(__file__).parent / "fixtures" / "sample_arxiv_response.xml").read_bytes()


def test_parse_tei_extracts_title_and_authors():
    paper = parse_tei_xml(FIXTURE_TEI)
    assert paper.title == "Attention Is All You Need But Free"
    assert "Ada Example" in paper.authors
    assert "Bo Sample" in paper.authors


def test_parse_tei_extracts_abstract():
    paper = parse_tei_xml(FIXTURE_TEI)
    assert "hybrid retrieval architecture" in paper.abstract


def test_parse_tei_extracts_sections_and_citation_markers():
    paper = parse_tei_xml(FIXTURE_TEI)
    assert len(paper.sections) == 2
    intro = paper.sections[0]
    assert intro.heading == "1. Introduction"
    assert intro.cited_refs[0] == ["b0"]

    method = paper.sections[1]
    assert method.heading == "2. Method"
    assert set(method.cited_refs[0]) == {"b0", "b1"}


def test_parse_tei_extracts_references():
    paper = parse_tei_xml(FIXTURE_TEI)
    assert set(paper.references.keys()) == {"b0", "b1"}
    ref0 = paper.references["b0"]
    assert ref0.title == "On Hybrid Search"
    assert ref0.year == "2021"
    assert ref0.doi == "10.1000/example1"
    assert paper.references["b1"].doi is None  # no DOI in fixture for b1


def test_build_chunks_from_paper_preserves_section_and_citations():
    paper = parse_tei_xml(FIXTURE_TEI)
    chunks = build_chunks_from_paper("doc-test", paper, chunk_size_chars=800, overlap_chars=100)

    # Abstract pseudo-section should always be first and present
    assert chunks[0].section == "Abstract"

    method_chunks = [c for c in chunks if c.section == "2. Method"]
    assert len(method_chunks) >= 1
    assert set(method_chunks[0].cited_refs) == {"b0", "b1"}

    # every chunk_id should be unique and namespaced under the doc_id
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(cid.startswith("doc-test-") for cid in ids)


def test_chunk_section_splits_long_paragraphs():
    paragraphs = [f"Sentence number {i} in a long paragraph about robotics." for i in range(30)]
    refs = [[] for _ in paragraphs]
    chunks = chunk_section("Results", paragraphs, refs, chunk_size_chars=200, overlap_chars=40)
    assert len(chunks) > 1
    for text, _refs in chunks:
        assert len(text) < 400  # allow slack since we don't split mid-sentence


def test_reciprocal_rank_fusion_boosts_overlap():
    bm25_results = [("a", 5.0), ("b", 3.0), ("c", 1.0)]
    dense_results = [("b", 0.9), ("a", 0.8), ("d", 0.5)]
    fused = reciprocal_rank_fusion(bm25_results, dense_results, k=60, top_k=4)
    fused_ids = [f.chunk_id for f in fused]
    assert set(fused_ids[:2]) == {"a", "b"}
    assert len(fused) == 4


def test_extract_json_handles_markdown_fences():
    raw = '```json\n{"claims": [{"text": "x", "citations": ["doc-test-0001"]}]}\n```'
    parsed = _extract_json(raw)
    assert parsed["claims"][0]["text"] == "x"


def test_parse_arxiv_atom_extracts_paper_metadata():
    results = parse_arxiv_atom(FIXTURE_ARXIV)
    assert len(results) == 1
    r = results[0]
    assert r.source == "arxiv"
    assert r.external_id == "2101.00001v1"
    assert r.title == "A Fictional Paper About Hybrid Retrieval"
    assert r.authors == ["Ada Example", "Bo Sample"]
    assert r.year == "2021"
    assert r.pdf_url == "http://arxiv.org/pdf/2101.00001v1"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))