# Worked use cases

Three small examples of what the pipeline does with a question, and how it flags claims you should check. All documents are synthetic: they were written for this repository, and the studies, companies and contract in them do not exist.

## What is real and what is a stand-in

The commands below run without Docker or model downloads. Install the dependencies first:

```bash
pip install -r requirements-dev.txt
```

| Part | In these examples |
|---|---|
| Markdown parsing, chunking, BM25, rank fusion | Real code |
| Qdrant | Real client in its in-memory mode, not a server |
| Embedding model and reranker | **Stand-ins** that compare shared words |
| LLM (Ollama) | **Stand-in**: the claims are written by hand in [`examples/cases.json`](../examples/cases.json) |
| NLI model | **Stand-in**: the verdict for each claim is also written by hand there |
| Rules that turn verdicts and citations into a status | Real code |
| GROBID (PDF parsing) | Not used; the examples are Markdown files |

So the output shows how the pipeline handles a given answer. It does not show how well the real models retrieve, write or judge.

Each command indexes all the documents in [`examples/`](../examples) together, then answers one question. The output shown is what the command prints, and `tests/test_examples.py` fails if it goes out of date.

## 1. A question across two papers

**Situation.** You have two studies on the same topic and want to know whether they agree. The [greenhouse study](../examples/greenhouse_study.md) found no difference in stem height. The [field study](../examples/field_study.md) found taller plants.

```bash
python -m examples.run_offline papers
```

```text
Stand-in models: retrieval ranks by shared words, and the claims and NLI verdicts
are scripted. None of this is real model output.

Question: Did shade cloth change the leaf size or stem height of basil plants?

Retrieved:
  1. greenhouse_study.md#Results
  2. greenhouse_study.md#Methods
  3. field_study.md#Methods
  4. field_study.md#Results
  5. greenhouse_study.md#Limitations

Claims:
  SUPPORTED: Stem height did not differ between shaded and unshaded plants.
    cites: greenhouse_study.md#Results
  SUPPORTED: Basil grew taller under shade cloth than without it.
    cites: field_study.md#Results
  UNSUPPORTED: The two studies disagree about height.
    cites: greenhouse_study.md#Results, field_study.md#Results
```

**What to notice.** The retrieved text comes from both studies, and each finding is cited to its own source. The third claim is true, but it is marked `UNSUPPORTED`: each source is checked on its own, and neither one mentions the other. The NLI verdict here is scripted as "neutral" to show this known [limitation](../README.md#limitations). Treat `UNSUPPORTED` as "check this yourself", not "false".

## 2. A citation the source doesn't support

**Situation.** You ask what the greenhouse study found about height and flavour, and the scripted answer gets it wrong. The first claim is true of the field study, but is cited to the greenhouse study. The second is about flavour, which the greenhouse study says it did not measure.

```bash
python -m examples.run_offline citation
```

```text
Stand-in models: retrieval ranks by shared words, and the claims and NLI verdicts
are scripted. None of this is real model output.

Question: In the greenhouse study, how did shade cloth affect the height and flavour of basil?

Retrieved:
  1. greenhouse_study.md#Methods
  2. greenhouse_study.md#Limitations
  3. greenhouse_study.md#Results
  4. field_study.md#Methods
  5. field_study.md#Results

Claims:
  CONTRADICTED: Plants under shade cloth grew taller than plants in full sun.
    cites: greenhouse_study.md#Results
  UNSUPPORTED: Shade cloth improved the flavour of the basil.
    cites: greenhouse_study.md#Limitations
  NO_CITATION: The excerpts do not say how dense the shade cloth was.
    cites: nothing
```

**What to notice.** Both cited sections were retrieved and are on topic, so a plain list of sources would look fine. The status separates a source that says the opposite (`CONTRADICTED`) from one that does not back the claim (`UNSUPPORTED`). `NO_CITATION` marks a claim with no source to check.

## 3. The same workflow on a made-up contract

**Situation.** You ask how a [made-up services agreement](../examples/services_agreement.md) can be ended. The scripted answer includes a penalty that the agreement never mentions, and cites a disputes clause that does not exist.

```bash
python -m examples.run_offline contract
```

```text
Stand-in models: retrieval ranks by shared words, and the claims and NLI verdicts
are scripted. None of this is real model output.

Question: How can either party end this agreement, and how much written notice is needed?

Retrieved:
  1. services_agreement.md#3. Termination
  2. services_agreement.md#Services Agreement between Northwind Orchard and Pixel Lantern (synthetic example)
  3. services_agreement.md#4. Confidentiality
  4. services_agreement.md#1. Term
  5. greenhouse_study.md#Greenhouse Basil Study (synthetic example)

Claims:
  SUPPORTED: Either party may end the agreement with sixty days written notice.
    cites: services_agreement.md#3. Termination
  UNSUPPORTED: The Client must pay a penalty for ending the agreement early.
    cites: services_agreement.md#3. Termination
  CITATION_NOT_FOUND: Disputes go to arbitration.
    cites: doc-invented-0000 (not retrieved)
```

**What to notice.** Nothing in the pipeline changes for this text; Markdown headings become sections, whatever the subject. The invented citation is caught without a model, because its id was not among the retrieved chunks.

This only shows that the workflow is not tied to papers. It is not a legal tool, no real legal document was processed, and the LLM prompt is still written for academic papers.

## Trying it with the real models

Start the services as described in the [README](../README.md#running-it), then upload the documents and ask a question:

```bash
for file in greenhouse_study field_study services_agreement; do
  curl -F "file=@examples/$file.md" http://localhost:8000/api/v1/documents/upload
done

curl http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Did shade cloth change the leaf size or stem height of basil plants?"}'
```

These examples have not been run with the real models, so no output is shown. Expect different claims and statuses from those above.
