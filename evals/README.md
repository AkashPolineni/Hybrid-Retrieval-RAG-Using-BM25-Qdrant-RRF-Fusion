# Retrieval evaluation

Compares four ways of ranking chunks on questions about your own documents:

| Method | What is scored |
|---|---|
| BM25 | lexical ranking only |
| Dense | embedding ranking only |
| RRF | both rankings fused |
| RRF + reranker | fused list reordered by the cross-encoder (what the API returns) |

Each question runs once through `pipeline.run_retrieval`, the function the API uses, and the ranking is scored after each stage. Metrics are Recall@k, MRR@k and nDCG@k with binary relevance (`metrics.py`), plus latency per stage.

## 1. Index your documents

Start the stack and upload the documents (see the main README). The commands below run inside the API container, where the models are already downloaded. `data/` is shared with your machine, so the files appear in `./data/evals/`. That folder is ignored by git.

## 2. Write questions

Create `data/evals/questions.txt` with one question per line. Write them as a user would ask them. Questions copied from a document's wording favour BM25.

## 3. Collect candidates and label them by hand

```bash
docker compose exec api python -m evals.label pool --questions data/evals/questions.txt
```

This writes `data/evals/sheet.csv` with the top 10 chunks of every method for each question, shuffled so you can't see which method found them. Open it in a spreadsheet and put `y` or `n` in the `relevant` column of every row. Then:

```bash
docker compose exec api python -m evals.label build --reviewer "Your Name"
```

The command refuses a sheet with blank answers, or a question with no relevant chunk. If your documents do answer such a question, retrieval missed it: find the chunk and add a row for it. Deleting the question would make the results look better than they are.

## 4. Run the comparison

```bash
docker compose exec api python -m evals.run --labels data/evals/labels.jsonl --k 5 10
```

It prints the tables and saves them to `data/evals/results.md`.

## Label file format

`labels.jsonl` has one JSON object per line. `evals.label build` writes it, but you can also write it by hand:

```json
{"id": "q001", "question": "How is fusion done?", "relevant_chunk_ids": ["doc-0123456789abcdef-0004"], "irrelevant_chunk_ids": ["doc-0123456789abcdef-0009"], "reviewed_by": "Your Name"}
```

| Field | Meaning |
|---|---|
| `id` | unique name for the question |
| `question` | text sent to retrieval |
| `relevant_chunk_ids` | every chunk that answers the question; at least one |
| `irrelevant_chunk_ids` | optional; chunks checked and rejected |
| `reviewed_by` | who checked the labels; the harness refuses an empty value |

A chunk id is made of a hash of the file's content and the chunk's position. Labels stay valid if you re-index the same files, but not if you change the chunk size or overlap. After such a change, clear the index, upload the files again and label again. Uploading alone is not enough, because files that are already indexed are skipped.

To clear the index, run `docker compose down`, delete `data/academic_rag.db` and `data/bm25_index.pkl`, and remove the Qdrant volume with `docker volume rm` (`docker volume ls` shows its name, which ends in `qdrant_storage`).

## Reading the results

- With few questions, one question moves the average a lot: with 20 questions, one more hit changes Recall by up to 0.05.
- Say whether an improvement is in points or relative. Going from 0.50 to 0.56 is 6 points, or 12% relative.
- Chunks that no method found were never judged, so Recall is relative to what was labelled, not to the whole collection.
- If you tune settings on these questions, measure the final numbers on different ones.

`tests/fixtures/toy_eval/` is an invented mini-corpus for testing this code with fake models. Scores from it mean nothing and should never be quoted.
