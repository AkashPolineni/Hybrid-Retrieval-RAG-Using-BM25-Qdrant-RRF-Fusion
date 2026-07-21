# Academic RAG

Hybrid search RAG for academic papers, with a verification layer that checks whether generated claims are actually supported by the sources cited for them.

Built entirely on free, self-hosted components. No API keys, no per-token billing, no cloud vendor lock-in.

## The problem this solves

Standard RAG attaches sources to an answer. It does not check whether those sources actually say what the answer claims. A retrieved chunk can be topically relevant to a question and still not support the specific sentence it gets cited against.

This system generates answers as individual, sentence-level claims, each with its own citation, then runs a separate verification pass — a natural language inference model — that checks whether the cited source *entails* the claim, *contradicts* it, or is merely *unrelated* to it. The output tells you which claims to trust and which to check yourself, instead of presenting every sentence with equal confidence.

## Architecture

```
PDF ──▶ GROBID ──▶ section-aware chunker ──▶ Qdrant (dense) + BM25 (lexical)
                                                        │
Question ──▶ embed ──▶ Reciprocal Rank Fusion ─────────┘
                              │
                     cross-encoder reranker
                              │
                    Ollama (claim-by-claim answer)
                              │
                  NLI verifier (claim ↔ cited source)
                              │
              SUPPORTED / CONTRADICTED / UNSUPPORTED
```

| Stage | Tool | Why |
|---|---|---|
| PDF and citation parsing | GROBID | Purpose-built for academic paper structure; resolves in-text citation markers to bibliography entries, not just raw text extraction |
| Lexical search | BM25 (in-process) | Catches exact term/entity matches dense embeddings miss |
| Dense search | Qdrant + sentence-transformers | Catches semantic matches BM25 misses |
| Fusion | Reciprocal Rank Fusion | Merges two rankings on incompatible score scales without normalization |
| Reranking | Cross-encoder | Scores query and chunk jointly for higher precision on the narrowed candidate set |
| Generation | Ollama | Local LLM, produces claim-level structured output |
| Verification | NLI cross-encoder | Classifies each (source, claim) pair as entailment, contradiction, or neutral |
| Discovery | arXiv API + Semantic Scholar API | Free search across the open literature for papers not yet indexed |

Every component runs locally. There is no dependency on a paid inference API or managed vector database.

## Screenshots

**Ask** — claim-by-claim answers, each with a verification verdict and the entailment/contradiction scores behind it.

![Ask tab](docs/screenshots/ask.png)

**Upload** — index a PDF; GROBID extracts sections, bibliography, and in-text citations.

![Upload tab](docs/screenshots/upload.png)

**Discover** — free search across arXiv and Semantic Scholar for papers not yet indexed.

![Discover tab](docs/screenshots/discover.png)

## Running it

Requires Docker Desktop.

```bash
git clone https://github.com/<your-username>/academic-rag.git
cd academic-rag
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1
```

Open `http://localhost:8000`.

First build downloads several model weights and takes a few minutes. First PDF upload is slower than subsequent ones while GROBID and the embedding models warm up.

### Memory

Ollama needs enough memory to load the model it's running. If Docker Desktop's memory allocation is too low, the model process gets killed mid-load. Under Docker Desktop → Settings → Resources, 8GB or more is recommended for an 8B parameter model.

## API

Interactive documentation is served at `/docs`. Core endpoints:

```
POST /api/v1/documents/upload            upload and index a PDF
POST /api/v1/documents/import-external   fetch and index a paper found via /external/search
GET  /api/v1/documents                   list indexed papers
POST /api/v1/search/hybrid               retrieval only, no generation
POST /api/v1/query                       full pipeline: retrieve, rerank, generate, verify
POST /api/v1/external/search              search arXiv and Semantic Scholar
```

Example query response:

```json
{
  "question": "What method does this paper propose?",
  "claims": [
    {
      "text": "The paper proposes weighted parameter averaging for merging heterogeneous LLMs.",
      "citations": ["doc-d510c641331f-0014"],
      "status": "SUPPORTED",
      "citation_checks": [
        {"chunk_id": "doc-d510c641331f-0014", "entailment_prob": 0.91, "contradiction_prob": 0.02, "neutral_prob": 0.07}
      ]
    }
  ],
  "num_supported": 1,
  "num_total": 1
}
```

## Project layout

```
app/
  main.py                  FastAPI entrypoint, loads all models once at startup
  config.py                 every setting, env-configurable
  api/routes/                 thin HTTP layer per resource
  core/
    pdf_parsing.py             GROBID client, TEI XML parsing
    chunking.py                  section-aware chunking with citation metadata
    fusion.py                      Reciprocal Rank Fusion
    vector_store.py                  Qdrant wrapper
    bm25_index.py                     in-process BM25, disk-persisted
    reranker.py                        cross-encoder reranking
    generation.py                       Ollama call, structured claim output
    verification.py                       NLI-based citation verification
    web_search.py                          arXiv + Semantic Scholar clients
    pipeline.py                             orchestrates all of the above
  db/                        SQLite: paper metadata and citation graph
  schemas/                    Pydantic request/response models
static/index.html            single-page frontend
tests/test_offline_logic.py   parsing, chunking, and fusion logic, no live services required
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/test_offline_logic.py -v
```

These tests run against static fixtures and don't require GROBID, Qdrant, or Ollama to be running. CI runs them on every push.

## Limitations

Verification checks each cited chunk independently against its claim. A claim that is only true when combining information from two separate chunks will not be recognized as supported by either one alone.

BM25 rebuilds its full index on every upsert. This is fast at the scale of a personal paper library (tens of thousands of chunks) and would need replacing with a proper search cluster at much larger scale.

GROBID's `consolidateCitations` option is off by default for speed. Turning it on resolves reference DOIs against CrossRef at the cost of slower ingestion.

## License

MIT