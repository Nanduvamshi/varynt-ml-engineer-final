# VARYNT — ML Engineer Final Assessment

A minimal embeddings + retrieval service for KeaBuilder. Accepts text inputs,
embeds them with sentence-transformers, stores them in Qdrant (HNSW + cosine
similarity), and returns the top-k most similar documents to a given query.

## Quickstart

```bash
git clone https://github.com/Nanduvamshi/varynt-ml-engineer-final.git
cd varynt-ml-engineer-final

python -m venv .venv
.venv\Scripts\activate              # Windows
# or: source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
copy .env.example .env              # Windows  (cp on macOS / Linux)

python -m scripts.seed_corpus       # loads 100 sample documents
uvicorn app.main:app --port 8000
```

Open http://localhost:8000/docs for the auto-generated Swagger UI.

## Stack

- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2` — 22 MB, 384-d, CPU-friendly, near-Ada quality on short text.
- **Vector DB**: **Qdrant** via the embedded `qdrant-client` (no server, no Docker). HNSW indexing under the hood, cosine similarity, persists to a local `./qdrant_db/` directory. The same `app/store.py` interface can be re-pointed at a hosted Qdrant cluster (`url=...`) or pgvector for production scale at 100k+ — no other code changes.
- **API**: FastAPI + Pydantic v2 + uvicorn.
- **Tests**: pytest, ~16 tests covering the store, search, invalid input, and an evaluation harness with `precision@1 ≥ 0.7` threshold.

## Endpoints

```bash
# Index a single document
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"external_id": "doc-yoga-1", "text": "yoga studio class booking page"}'

# Bulk index (efficient for large corpora — single batch encode)
curl -X POST http://localhost:8000/index/bulk \
  -H "Content-Type: application/json" \
  -d '[{"external_id":"doc-1","text":"first"},{"external_id":"doc-2","text":"second"}]'

# Search (cosine similarity over HNSW index)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "I run a yoga studio and need a class signup page", "top_k": 3}'

# Delete by external_id
curl -X DELETE http://localhost:8000/index/doc-yoga-1

# Stats: count, model, sample external IDs
curl http://localhost:8000/stats

# Health
curl http://localhost:8000/health
```

## Sample outputs

`samples/` holds:

- `corpus.json` — 100 hand-curated KeaBuilder-flavored documents across 10 categories (real estate, fitness, SaaS, e-commerce, education, local services, hospitality, agency, nonprofit, creator).
- `eval_set.json` — 20 hand-labeled `(query, expected_id)` pairs that drive the evaluation harness.
- `search_real_estate.json`, `search_yoga.json`, `search_saas_launch.json` — cached real top-k results showing semantic match across distinct phrasing.
- `search_off_topic.json` — a query unrelated to the corpus (`"what is the weather in tokyo today"`); top score below 0.4, demonstrating the system honestly admits "no good match" rather than always returning a confident hit.
- `eval_metrics.json` — output of `scripts/evaluate.py`: `precision@1`, `precision@3`, MRR, latency p50/p95.

Regenerate from a running pipeline:

```bash
python -m scripts.seed_corpus       # one-time, loads corpus.json into Qdrant
python -m scripts.generate_samples  # writes search_*.json
python -m scripts.evaluate          # writes eval_metrics.json
```

## Tests

```bash
python -m pytest -q
```

Runs ~16 tests against a temporary in-memory Qdrant collection (no impact on your `qdrant_db/` directory):

- `test_store.py` — upsert / get / delete roundtrip, bulk_upsert, overwrite-by-external-id, self-match scoring
- `test_search.py` — known queries against a 5-doc seed → known top-1 hits; off-topic query has low top score; top-k descending order
- `test_invalid_input.py` — empty query → 400; empty text → 400; non-existent delete → 404; health check → 200
- `test_evaluation.py` — `precision@1 ≥ 0.7` and `precision@3 ≥ 0.85` on the 20-pair eval set

## Project layout

```
.
├── app/
│   ├── main.py                    # FastAPI lifespan: warm Qdrant collection
│   ├── config.py                  # CHROMA_PATH, EMBEDDING_MODEL, COLLECTION_NAME
│   ├── store.py                   # Qdrant wrapper: upsert, search, delete, count
│   ├── observability.py           # structured JSON logging
│   └── api.py                     # POST /index, /index/bulk, /search; DELETE /index/{id}; GET /stats, /health
├── samples/                       # corpus, eval set, cached search outputs, eval metrics
├── scripts/
│   ├── seed_corpus.py             # bulk-loads corpus.json
│   ├── generate_samples.py        # runs example queries, writes search_*.json
│   └── evaluate.py                # runs eval_set.json, writes eval_metrics.json
└── tests/                         # pytest suite (~16 tests)
```

## Observability

Every API request emits one structured JSON log line via `app/observability.py`:

```json
{"event": "search.success", "query_hash": "a3f2b4c5", "top_k": 5, "result_count": 5, "top_score": 0.6234, "latency_ms": 18, "model": "sentence-transformers/all-MiniLM-L6-v2"}
```

Index, bulk index, delete, and error events are logged the same way. The
format works with any aggregator (Datadog, Grafana, ELK).

## Design choices and scaling

- **Why Qdrant embedded mode**: zero-setup for the reviewer (no Postgres, no Docker), real vector DB with HNSW under the hood, persistent across restarts. The same `app/store.py` interface can be backed by pgvector or Qdrant for production scale at 100k+ docs — see the form text answer for Q2 / Q3.
- **Embedding manually with sentence-transformers**: we encode in `app/store.py` and pass vectors directly to Qdrant — explicit and easy to swap the embedding model via `EMBEDDING_MODEL` env var.
- **Cosine over Euclidean / inner product**: embeddings are L2-normalized in MiniLM's default config; cosine is the natural choice and is bounded `[0, 1]` after my `1 - distance` transform — caller can threshold meaningfully.
- **HNSW over exact search**: HNSW recall is ~95% with much faster query at scale. Exact search would be fine at 100 docs but useless at 100k.
