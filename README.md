# Production RAG + LLM

Production-style chat API with retrieval-augmented generation, built on FastAPI, LangGraph, LanceDB, and local Ollama models — plus a React + shadcn/ui chat frontend.

A user message flows through security filtering, a response cache, hybrid document retrieval (dense + BM25), prompt augmentation, and a LangGraph agent with fallback routing — and returns an answer with cited sources.

```text
                        ┌─────────────────────────────────────────────┐
 React frontend ──────► │ POST /chat                                  │
 (Vite + shadcn/ui)     │                                             │
                        │ 1. SecurityPipeline   injection filter, PII │
                        │ 2. ResponseCache      TTL, thread-aware     │
                        │ 3. HybridRetriever    LanceDB ANN + BM25    │
                        │    └─ RRF fusion      rank-based merge      │
                        │ 4. ContextBuilder     prompt augmentation   │
                        │ 5. ProductionAgent    LangGraph + Ollama    │
                        │    └─ fallback model, graceful error node   │
                        │ 6. Output validation  PII mask, harm block  │
                        │ 7. Cache store + metrics                    │
                        └─────────────────────────────────────────────┘
```

## Stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, uvicorn, slowapi (rate limiting) |
| Agent | LangGraph state graph, ChatOllama (`llama3.2`), LangSmith tracing |
| Vector store | LanceDB (embedded, Arrow-native, persistent on disk) |
| Embeddings | Ollama `nomic-embed-text` (768-dim), contextual chunk embedding |
| Retrieval | Hybrid: cosine ANN + BM25 full-text search, fused with Reciprocal Rank Fusion |
| Chunking | `SemanticChunker` — paragraph/section/sentence boundaries with overlap |
| Frontend | Vite, React, TypeScript, shadcn/ui, Tailwind |
| Packaging | uv, Docker, docker-compose |

## RAG pipeline

**Ingestion** (`app/rag/ingestion.py`):

```text
text ─► SemanticChunker.find_boundaries()      char spans at natural breaks
     ─► LateChunkingEmbedder                   per-chunk embedding with a
        .embed_document_with_chunks()          512-char context prefix, blended
                                               0.8 chunk / 0.2 document vector,
                                               L2-normalized
     ─► LanceRetriever.add_chunks()            merge-insert (upsert) + FTS index
```

**Retrieval** (`app/rag/retriever.py`):

```text
query ─► embed_query()                         normalized query vector
      ─► dense ANN search (cosine, top 3k)  ┐
      ─► BM25 FTS search (top 3k)           ├─► RRF fusion: Σ weight / (rank + 60)
                                            ┘    ─► top-k chunks
```

RRF scores are tiny by construction — the maximum is ~`1/(rrf_k+1)` ≈ 0.016 with the default `rrf_k=60`. Keep `RAG_MIN_SCORE_THRESHOLD` well below that (default `0.0`).

**Augmentation** (`app/rag/context_builder.py`): retrieved chunks are formatted into a transparent `--- RETRIEVED CONTEXT ---` block with per-source doc IDs and scores, truncated to `RAG_MAX_CONTEXT_CHARS`. If nothing is retrieved, the bare query passes through unaugmented.

RAG failures never break chat: retrieval errors are logged, counted (`rag_fallbacks`), and the agent runs with the bare query.

## API

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/chat` | rate-limited | Chat with RAG. Returns answer + `rag_sources` (doc ID, char span, RRF score, dense/sparse rank, preview). |
| `POST` | `/ingest` | `X-API-Key` (required) | Ingest a document into the vector store. **Disabled (503) until `RAG_INGEST_API_KEY` is set.** |
| `GET` | `/health` | — | Component checks incl. `rag_retriever`. |
| `GET` | `/ready` | — | 200 only after full initialization. |
| `GET` | `/metrics` | `X-API-Key` if `ADMIN_API_KEY` set | Requests, errors, latency percentiles, cache hit rate, RAG counters. |
| `GET` | `/cache/stats` | `X-API-Key` if `ADMIN_API_KEY` set | Cache hits/misses/entries. |

`ChatRequest` accepts an optional `rag_doc_filter` to restrict retrieval to one document (validated against `^[\w.-]+$` before reaching the LanceDB filter).

### Examples

```powershell
# Ingest
$body = @{ text = "Project Atlas uses blue-green deployments..."; doc_id = "atlas-guide" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8001/ingest -Method POST `
  -ContentType "application/json" -Headers @{ "X-API-Key" = $env:RAG_INGEST_API_KEY } -Body $body

# Chat
$body = @{ message = "What is the rollback threshold in Atlas?"; thread_id = "demo-1" } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8001/chat -Method POST -ContentType "application/json" -Body $body
```

Response includes cited sources:

```json
{
  "response": "...the rollback threshold in Atlas is a 5% error rate over a 2-minute window...",
  "model_used": "primary",
  "rag_sources": [
    { "doc_id": "atlas-guide", "start_char": 0, "end_char": 249,
      "score": 0.0163, "dense_rank": 1, "sparse_rank": 2, "text_preview": "..." }
  ]
}
```

## Setup

### Prerequisites

- Python 3.12+, [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- Node 20+ (frontend only)

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

### Backend

```powershell
uv sync
Copy-Item .env.example .env   # then fill in keys (see Configuration)
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001
```

### Frontend

```powershell
cd frontend
npm install
npm run dev    # http://localhost:5173
```

The frontend targets `http://127.0.0.1:8001` by default; override with `VITE_API_BASE`. The backend allows CORS from `localhost:5173` in dev.

### Bulk ingestion

Drop `.txt` / `.pdf` files into `documents/` and run:

```powershell
uv run python scripts/ingest_docs.py     # PDF text + table extraction via pdfplumber
uv run python scripts/check_ingestion.py # verify chunk counts
```

Use the script (not `/ingest`) for large batches — the endpoint rebuilds the FTS index per call.

### Docker

```powershell
docker compose up --build
```

Brings up Ollama (loopback-only port) and the API on `:8001`. Pull models into the container volume once: `docker exec ollama ollama pull llama3.2` (and `nomic-embed-text`).

## Configuration

Environment variables (or `.env`), validated via pydantic-settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | required | Present in settings; agent currently uses Ollama. |
| `PRIMARY_MODEL` / `FALLBACK_MODEL` | `llama3.2` | Agent models. |
| `LANGCHAIN_API_KEY` | required | LangSmith tracing. |
| `LANGCHAIN_PROJECT` | `production-rag-llm-api` | LangSmith project. |
| `APP_ENV` | `development` | Environment label. |
| `RATE_LIMIT` | `20/minute` | slowapi limit on `/chat`. |
| `CACHE_TTL_SECONDS` | `300` | Response cache TTL. |
| `RAG_ENABLED` | `true` | Master switch; API runs without RAG if init fails. |
| `RAG_DB_PATH` | `./lancedb_data` | LanceDB directory. |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model. |
| `RAG_OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint for embeddings. |
| `RAG_TOP_K` | `6` | Chunks returned per query. |
| `RAG_DENSE_WEIGHT` | `0.7` | RRF weight for dense results (sparse gets `1 - x`). |
| `RAG_MAX_CONTEXT_CHARS` | `3500` | Context budget injected into the prompt. |
| `RAG_MIN_SCORE_THRESHOLD` | `0.0` | RRF score floor — keep below ~0.016 (see RAG pipeline). |
| `RAG_INGEST_API_KEY` | empty | **Required to enable `/ingest`.** Compared in constant time. |
| `ADMIN_API_KEY` | empty | When set, `/metrics` and `/cache/stats` require `X-API-Key`. |

## Project structure

```text
app/
  main.py               FastAPI app: lifespan, endpoints, auth, CORS, error handlers
  agent.py              LangGraph graph: primary → fallback → error node, thread memory
  security.py           Injection filter, PII masking (in/out), harmful-output blocking
  cache.py              Thread-aware in-memory TTL cache
  monitoring.py         JSON logging, MetricsCollector (incl. RAG counters), RequestTimer
  config.py             pydantic-settings configuration
  models.py             Request/response models incl. RAGSource
  rag/
    chunker.py          SemanticChunker — boundary detection + overlap
    embedder.py         LateChunkingEmbedder — contextual chunk embeddings via Ollama
    retriever.py        LanceRetriever — LanceDB hybrid search + RRF fusion
    context_builder.py  ContextBuilder — prompt augmentation with budget
    ingestion.py        DocumentIngestionPipeline — text/file/directory ingestion
scripts/
  ingest_docs.py        Bulk ingest documents/ (.txt, .pdf with table extraction)
  check_ingestion.py    Verify store contents
frontend/               Vite + React + shadcn/ui chat client with source citations
tests/                  Script-style tests (agent, cache, sanitizer, logging)
```

## Operational notes & limitations

- **Single-process state**: cache, metrics, rate limiter, and LangGraph `MemorySaver` are all in-memory and per-process. Multiple workers/replicas need Redis (cache + limiter) and a persistent checkpointer.
- **Blocking work is off the event loop**: retrieval, agent invocation, and ingestion run via `asyncio.to_thread`.
- **No streaming**: responses return whole; local llama3.2 means multi-second latencies. SSE streaming is the next UX improvement.
- **Token metrics are estimates** (word count × 1.3), not provider-reported usage.
- **FTS index is fully rebuilt on every ingest** — fine at small scale; schedule it as a background job for large tables. For >~5,000 rows, build the ANN index: `retriever.create_ann_index()`.
- **"Late chunking" naming**: the embedder implements contextual chunk embedding (512-char context prefix + 20% document-vector blend), not token-level late chunking with span pooling.
- **Cached responses don't include `rag_sources`**, and the cache key ignores corpus changes — re-ingested documents take effect for repeated queries after TTL expiry (default 5 min).
- **PII/injection filters are regex-based** — a protective layer, not a compliance guarantee.
- In production: set `RAG_INGEST_API_KEY` and `ADMIN_API_KEY`, restrict CORS origins, and front the API with TLS.
