# Academic RAG

Hybrid search RAG for academic papers, with a verification layer that checks whether generated claims are actually supported by the sources cited for them. It also indexes plain-text and Markdown documents.

Built entirely on free, self-hosted components. No API keys, no per-token billing, no cloud vendor lock-in.

## The problem this solves

Standard RAG attaches sources to an answer. It does not check whether those sources actually say what the answer claims. A retrieved chunk can be topically relevant to a question and still not support the specific sentence it gets cited against.

This system generates answers as individual, sentence-level claims, each with its own citation, then runs a separate verification pass — a natural language inference model — that checks whether the cited source *entails* the claim, *contradicts* it, or is merely *unrelated* to it. The output tells you which claims to trust and which to check yourself, instead of presenting every sentence with equal confidence.

## Architecture

```
PDF ──────▶ GROBID ──────┐
.txt / .md ▶ text parser ┴▶ section-aware chunker ──▶ Qdrant (dense) + BM25 (lexical)
                                                        │
Question ──▶ embed ──▶ Reciprocal Rank Fusion ─────────┘
                              │
                     cross-encoder reranker
                              │
                    Ollama (claim-by-claim answer)
                              │
                  NLI verifier (claim ↔ cited source)
                              │
   SUPPORTED / CONTRADICTED / UNSUPPORTED / CITATION_NOT_FOUND / NO_CITATION
```

| Stage | Tool | Why |
|---|---|---|
| PDF and citation parsing | GROBID | Purpose-built for academic paper structure; resolves in-text citation markers to bibliography entries, not just raw text extraction |
| Text parsing | Built-in parsers | Plain text becomes one section; Markdown `#` headings become sections. Neither has citation metadata |
| Lexical search | BM25 (in-process) | Catches exact term/entity matches dense embeddings miss |
| Dense search | Qdrant + sentence-transformers | Catches semantic matches BM25 misses |
| Fusion | Reciprocal Rank Fusion | Merges two rankings on incompatible score scales without normalization |
| Reranking | Cross-encoder | Scores query and chunk jointly for higher precision on the narrowed candidate set |
| Generation | Ollama | Local LLM, produces claim-level structured output |
| Verification | NLI cross-encoder | Classifies each (source, claim) pair as entailment, contradiction, or neutral |
| Discovery | arXiv API + Semantic Scholar API | Free search across the open literature for papers not yet indexed |

All models and databases run locally, with no paid inference API or managed vector database. Paper discovery is the exception: it calls the public arXiv and Semantic Scholar APIs.

## Screenshots

**Upload** — index a document; for PDFs, GROBID extracts sections, bibliography, and in-text citations. (Screenshot taken before text and Markdown support was added.)

![Upload tab](docs/screenshots/upload.png)

**Discover** — free search across arXiv and Semantic Scholar for papers not yet indexed.

![Discover tab](docs/screenshots/discover.png)

**Result** — The final answer with its citations
![Result tab](docs/screenshots/result.png)

## Running it

Requires Docker Desktop.

```bash
git clone https://github.com/AkashPolineni/hybrid-retrieval-rag-using-bm25-qdrant-rrf-fusion.git
cd hybrid-retrieval-rag-using-bm25-qdrant-rrf-fusion
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1
```

Open `http://localhost:8000`.

First build downloads several model weights and takes a few minutes. First PDF upload is slower than subsequent ones while GROBID and the embedding models warm up.

### Memory

Ollama needs enough memory to load the model it's running. If Docker Desktop's memory allocation is too low, the model process gets killed mid-load. Under Docker Desktop → Settings → Resources, 8GB or more is recommended for an 8B parameter model.

## Worked use cases

[docs/USE_CASES.md](docs/USE_CASES.md) walks through three short examples on synthetic documents: a question across two papers, a citation the source doesn't support, and the same workflow on a made-up contract. They run without Docker or model downloads, using scripted stand-ins for the models:

```bash
pip install -r requirements-dev.txt
python -m examples.run_offline
```

## API

Interactive documentation is served at `/docs`. Core endpoints:

```
POST /api/v1/documents/upload            upload and index a .pdf, .txt or .md file
POST /api/v1/documents/import-external   fetch and index a paper found via /external/search
GET  /api/v1/documents                   list indexed papers
POST /api/v1/search/hybrid               retrieval only, no generation
POST /api/v1/query                       full pipeline: retrieve, rerank, generate, verify
POST /api/v1/external/search              search arXiv and Semantic Scholar
```

Uploads and imports are limited to 50 MB (`MAX_UPLOAD_MB`). Uploading a file whose content is already indexed returns the existing document with `"already_indexed": true`.

Example query response (values are illustrative; `retrieved_context`, the list of source chunks, is left out):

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
      ],
      "missing_citations": []
    }
  ],
  "num_supported": 1,
  "num_total": 1
}
```

### Claim statuses

| Status | Meaning |
|---|---|
| `SUPPORTED` | at least one cited chunk entails the claim, none contradicts it, and every cited chunk was retrieved |
| `CONTRADICTED` | a cited chunk contradicts the claim |
| `UNSUPPORTED` | the cited chunks neither entail nor contradict it |
| `CITATION_NOT_FOUND` | the model cited a chunk it was not given, listed in `missing_citations` |
| `NO_CITATION` | the model gave no citation |

## Results

Not measured yet. The evaluation harness is in place, but it has not been run on a labelled question set, so this README makes no claim about retrieval quality or speed.

Once you have indexed documents and labelled questions as described in [evals/README.md](evals/README.md), this command compares BM25, dense, RRF and RRF + reranker on Recall@k, MRR@k, nDCG@k and latency:

```bash
docker compose exec api python -m evals.run --labels data/evals/labels.jsonl --k 5 10
```

## Project layout

```
app/
  main.py                  FastAPI entrypoint, loads all models once at startup
  config.py                 every setting, env-configurable
  api/routes/                 thin HTTP layer per resource
  core/
    parsers.py                parser interface: PDF, plain text, Markdown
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
evals/                       retrieval evaluation: metrics, labelling tool, comparison command
examples/                    synthetic documents and the offline use-case runner
tests/                       offline tests, no live services or model downloads required
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest
```

The tests use static fixtures, Qdrant's in-memory mode, and small fakes in place of the ML models, so GROBID, Qdrant, and Ollama don't need to be running. CI runs ruff and the tests on every pull request and every push to `main`. The real models and services are not covered by CI.

## Limitations

GROBID links citations to paragraphs here, not to sentences. When a long paragraph is split, each of its chunks lists all of the paragraph's references.

Qdrant, BM25, and SQLite share no transaction. If a write fails, ingestion undoes the others; if the process is killed halfway, leftovers stay searchable until the same file is uploaded again.

BM25 lives inside the API process, so run a single uvicorn worker.

There is no authentication, and `import-external` downloads whatever URL it is given. Run it on your own machine or behind a proxy that controls access, not on the open internet.

Verification checks each cited chunk independently against its claim. A claim that is only true when combining information from two separate chunks will not be recognized as supported by either one alone.

BM25 rebuilds its full index on every upsert. This suits a personal paper library but would need replacing with a proper search engine at a much larger scale. Rebuild time has not been measured.

GROBID's `consolidateCitations` option is off by default for speed. Turning it on resolves reference DOIs against CrossRef at the cost of slower ingestion.

## License

MIT
