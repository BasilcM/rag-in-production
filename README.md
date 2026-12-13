# rag-in-production

A small, complete, **production-shaped RAG system on PostgreSQL + pgvector**: structure-aware chunking, pluggable embeddings, hybrid search (vectors + full-text, fused with RRF), optional reranking, grounded answers with checked citations, multi-tenant access control, an API with metrics, and scripts to evaluate retrieval and benchmark vector indexes.

It's the companion code for the article series **"RAG in Production: From Embeddings to Scale"** by [Basil Chacko Mathew](https://basilchackomathew.com):

1. RAG in 2026: what changed, and when you still need it
2. Build a RAG pipeline from scratch on Postgres + pgvector
3. Vector databases and indexes, explained with benchmarks
4. Retrieval quality: hybrid search, reranking and evals
5. RAG in production: ingestion, multi-tenancy and scale

Everything runs offline (a deterministic hashing embedder and an extractive answerer), so you can try it without any API key. Switch to a real embedding model, reranker and LLM with environment variables.

```
            ingest                                  query
  docs ──▶ chunk (headings kept) ──▶ embed ──▶ ┌──────────────────────────┐
                                               │ PostgreSQL + pgvector     │
                                               │ documents · chunks        │◀── tenant + ACL filter
                                               │ HNSW (vectors) · GIN (FTS)│
                                               └────────────┬─────────────┘
                                         vector top-30 ─────┤───── keyword top-30
                                                            ▼
                                                 RRF fusion ─▶ rerank ─▶ top-k
                                                            ▼
                                       LLM with numbered sources ─▶ answer + checked citations
```

## Quick start

```bash
pip install -r requirements.txt
# Postgres with pgvector (or: docker compose -f deploy/docker-compose.yml up -d db)
export DATABASE_URL=postgresql://postgres:postgres@localhost/rag

python scripts/build_corpus.py --out data/pydocs        # real text: the Python stdlib's own docs
python scripts/ingest.py data/pydocs --tenant demo      # idempotent: re-runs skip unchanged docs
python scripts/eval_retrieval.py --tenant demo          # vector vs keyword vs hybrid

uvicorn api.main:app --port 8000
curl -s localhost:8000/v1/ask -H "Authorization: Bearer dev-key" \
  -H "Content-Type: application/json" -d '{"query":"how do I parse command line arguments"}'

pytest -q                                               # 14 tests (7 need DATABASE_URL)
```

Use real models (any OpenAI-compatible embeddings endpoint, any `/rerank` endpoint, Claude or OpenAI-compatible LLMs):

```bash
export EMBEDDER=openai EMBED_MODEL=text-embedding-3-small EMBED_DIM=1536 OPENAI_API_KEY=...
# or a self-hosted model via TEI / vLLM / Ollama:
export EMBEDDER=openai EMBED_BASE_URL=http://tei:8080/v1 EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B EMBED_DIM=1024
export RERANK_URL=http://tei-reranker:8080/rerank
export LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-5-5 ANTHROPIC_API_KEY=...
```

## Measured results

All on a 2-vCPU, 7 GB VM, PostgreSQL 16, pgvector 0.6 (the distro package). Raw numbers are in `results/`.

**Index benchmark** (`scripts/bench_index.py`, 100k vectors × 384 dims, 200 queries, recall@10 vs an exact scan):

| | build | size | recall@10 | p50 latency |
|---|---|---|---|---|
| exact scan (no index) | – | – | 1.000 | 35.6 ms |
| HNSW m=16, ef_search=40 | 48 s | 195 MB | 0.821 | 2.3 ms |
| HNSW ef_search=80 | | | 0.924 | 3.3 ms |
| HNSW ef_search=160 | | | 0.978 | 6.3 ms |
| HNSW ef_search=320 | | | 0.998 | 12.8 ms |
| IVFFlat lists=316, probes=10 | 3.7 s | 158 MB | 0.565 | 1.8 ms |
| IVFFlat probes=40 | | | 0.898 | 6.7 ms |

**Filtered search** (one tenant = 1% of rows, HNSW ef_search=40): the index returned on average **0.38 of the 10 requested rows**; ef_search=400 returned 3.9. That's why `PgVectorStore.vector_search` uses `hnsw.iterative_scan` on pgvector ≥ 0.8 and falls back to an exact scan otherwise (see the test `test_small_tenant_is_not_starved_by_hnsw_filtering`).

**Retrieval quality** (`scripts/eval_retrieval.py`, 42 questions over 88 stdlib modules, offline hash embedder):

| mode | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|
| vector | 52% | 74% | 0.62 |
| keyword | 55% | 86% | 0.68 |
| hybrid (RRF) | 57% | 88% | 0.70 |

The hash embedder is a lexical baseline, not a semantic model; run the same script with a real embedding model and reranker to measure your setup.

**API load test** (`scripts/loadtest.py`, `/v1/search` hybrid, 2 uvicorn workers on the same VM as Postgres): 159 req/s at p50 6 ms with one client; ~270 req/s at saturation. Without `uvicorn[standard]` the same keep-alive requests took ~52 ms each.

## Layout

```
rag/
  chunking.py     heading-aware chunking with overlap; title + section prefixed for embedding
  embeddings.py   OpenAI-compatible embedder (batched, cached) + offline hash embedder
  store.py        Postgres schema, atomic upserts, vector + full-text search, tenant/ACL filters
  retrieval.py    RRF fusion, HTTP reranker, hybrid search
  generate.py     numbered-source prompts, citation checks, refusal when unsupported
  pipeline.py     ingest (idempotent by content hash) and ask
api/main.py       FastAPI: ingest, delete, search, ask, health, readiness, Prometheus metrics
scripts/          build_corpus, ingest, eval_retrieval, bench_index, loadtest
evals/            retrieval questions (JSONL)
deploy/           docker compose with pgvector
results/          raw benchmark and eval output
```

MIT licensed.
