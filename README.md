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

**Streaming chat (`/chat/stream`, SSE):** same request body as `/chat`, but the response is a Server-Sent Events stream. Frames arrive in order — `sources` (always first, the `rag_sources` list) → `token` (zero or more response deltas) → `done` (the full `ChatResponse`). The `done` event's `response` field is the security-validated text and **must replace** the streamed tokens (PII masking / harmful-content blocking applies only to the final text). An `error` frame is terminal.

```bash
# curl — -N disables buffering so frames print as they arrive
curl -N -X POST http://localhost:8001/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"What is the rollback threshold in Atlas?","thread_id":"demo-1"}'
```

```text
event: sources
data: {"rag_sources": [{"doc_id": "atlas-guide", ...}]}

event: token
data: {"t": "The rollback"}

event: token
data: {"t": " threshold is..."}

event: done
data: {"response": "The rollback threshold is...", "model_used": "primary", "rag_sources": [...]}
```

The frontend consumes this via `streamChat()` in `frontend/src/lib/api.ts`.

### Adding a document at runtime

`/ingest` is a live HTTP endpoint — you can add a document **while the server is running**, with no restart. The endpoint writes through the same in-process `rag_retriever` singleton into the persisted LanceDB volume, so newly indexed chunks are searchable on the **very next `/chat`**.

Requirements (enforced in `app/main.py`):

- `RAG_INGEST_API_KEY` must be set, or the endpoint returns `503`. Pass it as the `X-API-Key` header.
- Body is `{ text, doc_id?, metadata? }` — only `text` is required; `doc_id` is auto-generated (UUID) if omitted, and re-using a `doc_id` upserts (overwrites) rather than duplicating.

**Option A — endpoint (single doc, raw text, server already up):**

```powershell
# PowerShell
$body = @{
  text     = "Your new document text goes here..."
  doc_id   = "my-new-doc"
  metadata = @{ source_file = "manual-entry" }
} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8001/ingest -Method POST `
  -ContentType "application/json" -Headers @{ "X-API-Key" = $env:RAG_INGEST_API_KEY } -Body $body
```

```bash
# curl / Bash
curl -X POST http://localhost:8001/ingest \
  -H "X-API-Key: $RAG_INGEST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"Your new document text...","doc_id":"my-new-doc"}'
```

The response reports `chunks_indexed` and `elapsed_seconds`. For raw text this is the path to use mid-conversation — no interruption, instant availability.

**Option B — file on disk (`.pdf` / `.txt`):** drop it into `documents/` and run the bulk script (see [Bulk ingestion](#bulk-ingestion)). It extracts text (PDF tables → Markdown), uses the filename stem as `doc_id`, and writes to the same `RAG_DB_PATH`, so it's also live for the running API on its next query.

> **Cache caveat:** the response cache is keyed on query text and ignores corpus changes. A question you already asked *before* the ingest may return a stale cached answer that doesn't reflect the new document — vary the wording or wait for the cache TTL (default 5 min) to expire. See [Operational notes](#operational-notes--limitations).

### Operational endpoints

Health, readiness, and observability endpoints — useful for probes, dashboards, and debugging mid-session.

**`GET /health`** — component check; always `200`. Reports `"healthy"` only when every component (`security`, `cache`, `metrics`, `agent`, `rag_retriever`) is up, else `"starting"`. No auth.

```bash
curl http://localhost:8001/health
```

```json
{ "status": "healthy", "environment": "development", "version": "1.0.0",
  "checks": { "security": true, "cache": true, "metrics": true, "agent": true, "rag_retriever": true } }
```

**`GET /ready`** — readiness probe (Kubernetes-style). Returns `200` only after full initialization; `503` while still starting. Use this to gate traffic, `/health` to inspect which component is down.

```bash
curl -i http://localhost:8001/ready
```

**`GET /metrics`** — request counts, error rate, latency, cache hit rate, and RAG counters (`rag_retrievals`, `rag_avg_chunks_used`). Requires `X-API-Key` **only when `ADMIN_API_KEY` is set**; open otherwise.

```powershell
Invoke-RestMethod -Uri http://localhost:8001/metrics `
  -Headers @{ "X-API-Key" = $env:ADMIN_API_KEY }
```

```json
{ "total_requests": 42, "total_errors": 1, "error_rate": "2.38%",
  "avg_latency_ms": 1834.2, "cache_hit_rate": "19.05%",
  "total_input_tokens": 1290, "total_output_tokens": 5021,
  "rag_retrievals": 30, "rag_avg_chunks_used": 4.2 }
```

**`GET /cache/stats`** — cache hits / misses / entry count. Same admin gating as `/metrics`.

```bash
curl http://localhost:8001/cache/stats -H "X-API-Key: $ADMIN_API_KEY"
```

> Metrics are in-process and per-worker — values reset on restart and aren't aggregated across replicas (see [Operational notes](#operational-notes--limitations)).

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

## Node.js backend (`backend-node`)

A TypeScript port of the Python backend with the **same HTTP contract** — same routes, request/response shapes, SSE protocol, security filters, RRF retrieval, and metrics. Either backend serves the same frontend interchangeably.

| Python (`backend-python`) | Node (`backend-node`) |
| --- | --- |
| FastAPI + uvicorn | Express |
| pydantic-settings | zod-validated env (`getSettings()`) |
| slowapi | express-rate-limit |
| LangGraph + ChatOllama (Python) | LangGraph.js + `@langchain/ollama` |
| LanceDB (Python) + PyArrow | `@lancedb/lancedb` + `apache-arrow` |
| pytest | vitest (88 tests) |

Run (default port `8000`):

```powershell
cd backend-node
npm install
npm run dev          # tsx watch, :8000
# or: npm run build && npm start
```

Scripts mirror the Python ones:

```powershell
npm run ingest           # bulk-ingest documents/ (.txt, .pdf via pdf-parse)
npm run check-ingestion  # per-doc chunk summary
npm run smoke            # live end-to-end check (needs Ollama running)
npm test                 # vitest
```

Same env vars as the Python backend (see [Configuration](#configuration)), read from `backend-node/.env`. `PORT` (default `8000`) is Node-only.

**Behavioural deltas** (port-forced):

- Agent `baseUrl` is wired to `RAG_OLLAMA_URL` (Python `ChatOllama` defaults to localhost).
- LangSmith tracing comes from `LANGCHAIN_*` env auto-pickup, not `@traceable` decorators.
- LangGraph.js forbids a node named after a state channel, so the error node is `error_handler` (Python used `error`).
- PDF ingestion uses `pdf-parse` (plain page text); the pdfplumber table→Markdown extraction is Python-only.

### Switching backends from the frontend

The frontend chat header has a backend toggle (Python / Node). The choice persists in `localStorage` and switching starts a fresh conversation thread (each backend keeps its own in-memory `MemorySaver`). Backend URLs come from `frontend/src/lib/api.ts`:

| Env var | Default |
| --- | --- |
| `VITE_API_BASE_PYTHON` | `http://127.0.0.1:8001` |
| `VITE_API_BASE_NODE` | `http://127.0.0.1:8000` |

Run both backends at once (Python `:8001`, Node `:8000`); both already allow CORS from the Vite dev origin `:5173`.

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

---

## Code walkthrough

This section explains the project's source code block by block — every class, function, and significant logical unit. It is grouped by area: the Python backend (`app/`), the RAG subsystem (`app/rag/`), the scripts, the tests, the React frontend (`frontend/`), and the build/infra files. Standard shadcn/ui primitives under `frontend/src/components/ui/` are generated boilerplate and are summarised collectively rather than line by line.

### Backend — `app/`

#### `app/config.py` — centralised configuration

Loads and validates all runtime configuration from environment variables / `.env` using `pydantic-settings`.

- **`Settings(BaseSettings)`** — a typed settings class. Every attribute is one config key. Fields without a default (`openai_api_key`, `langchain_api_key`) are *required* — the app refuses to start if they're missing. Fields with defaults (`primary_model="llama3.2"`, `rate_limit="20/minute"`, etc.) are optional overrides. The RAG block (`rag_*`) controls retrieval; the inline comments flag the important gotcha that `rag_min_score_threshold` is compared against tiny RRF scores (`~0.016`), so it must stay near `0.0`.
- **`cors_allow_origins`** — a comma-separated string (env vars can't be lists), defaulting to the local Vite dev ports.
- **`cors_origins_list` (property)** — splits that string into a clean `list[str]`, trimming blanks. This is what FastAPI's CORS middleware actually consumes.
- **`model_config`** — tells pydantic to read `.env` and to silently `ignore` any unknown env vars instead of erroring.
- **`is_production` (property)** — convenience boolean, true when `app_env == "production"`.
- **`get_settings()`** — wrapped in `@lru_cache` so `Settings()` is instantiated exactly once per process and reused everywhere; this avoids re-parsing `.env` on every call and gives a single shared config object.

#### `app/models.py` — request/response schemas

Pydantic models defining the API contract; FastAPI uses them for validation and OpenAPI docs.

- **`RAGSource`** — one retrieved chunk surfaced to the client for transparency: which document (`doc_id`), the character span (`start_char`/`end_char`), the fused `score`, the `dense_rank`/`sparse_rank` it held in each search backend, and a `text_preview` (only the first 200 chars, never the whole chunk).
- **`ChatRequest`** — the `/chat` input. `message` is required and length-bounded (1–10 000 chars). `thread_id` defaults to `"default"` and keys conversation memory + cache. `rag_doc_filter` optionally restricts retrieval to a single document.
- **`ChatResponse`** — the `/chat` output: the answer `response`, echoed `thread_id`, which `model_used` (`primary`/`fallback`/`cache`/`error_handler`), whether it was `cached`, the `processing_time_ms`, the list of `rag_sources`, and a UTC `timestamp` generated via a `default_factory`.
- **`HealthResponse`** — `status`, `environment`, `version`, and a `checks` dict of component → bool.
- **`MetricResponse`** — the shape returned by `/metrics`: counts, rates (as preformatted `%` strings), latency, token totals, and the two RAG counters.
- **`ErrorResponse`** — the uniform error envelope (`error`, `message`, `detail`, `request_id`) used by all exception handlers.
- **`IngestRequest` / `IngestResponse`** — the `/ingest` contract: raw `text` (required), an optional `doc_id` (auto-generated if omitted), arbitrary `metadata`; the response reports how many chunks were indexed, elapsed time, success, and any errors.

#### `app/security.py` — input/output guardrails

Four classes implementing a regex-based defence layer.

- **`InputSanitizer`**
  - **`INJECTION_PATTERNS`** — a large list of regex strings covering prompt-injection categories: "ignore previous instructions", system-prompt extraction, role switching ("you are now DAN"), jailbreak keywords, prompt delimiters, data exfiltration, tool-abuse, XML prompt-markup (`<system>` …), and common injection phrases.
  - **`__init__`** — pre-compiles every pattern with `re.IGNORECASE` once, so matching is cheap per request.
  - **`check(text)`** — returns `(is_safe, reason)`; `False` + a fixed reason string on the first pattern that matches, else `(True, None)`.
  - **`clean(text)`** — neutralises delimiter-style attacks: collapses runs of `---`/`===`, breaks up `{{`/`}}` template braces (so they can't be interpreted as template injection), and trims whitespace.
- **`PIIDetector`**
  - **`PATTERNS`** — a dict of named regexes for ~20 PII/secret types (email, phone, IPv4/6, credit card, SSN, Aadhaar, PAN, UPI, IFSC, JWT, AWS/GitHub/OpenAI keys, private keys, bearer tokens, DB connection strings, etc.).
  - **`MASK_MAP`** — maps each type to its redaction marker (e.g. `email → [EMAIL_REDACTED]`).
  - **`detect(text)`** — returns a dict of `{pii_type: [matches]}` for every type present.
  - **`mask(text)`** — runs every pattern's `sub()` to replace all detected PII with its marker.
- **`OutputValidator`**
  - **`HARMFUL_PATTERNS`** — compiled regexes for harmful-content categories (violence, malware, fraud, self-harm, weapon construction).
  - **`__init__`** — owns a `PIIDetector` instance.
  - **`validate(output)`** — first masks any PII leaked into the model's output (recording a warning), then if any harmful pattern matches, replaces the *entire* response with `"[Response blocked; potentially harmful content]"`. Returns `(cleaned_output, warnings)`.
- **`SecurityPipeline`** — the single facade wired into the API.
  - **`check_input(text)`** — runs injection check → clean → PII mask, returning `(is_allowed, cleaned_text, notes)`. On a blocked injection it short-circuits with `(False, "", [reason])`.
  - **`check_output(text)`** — delegates to `OutputValidator.validate`.
  - Both methods carry `@traceable` so they appear as spans in LangSmith.

#### `app/cache.py` — thread-aware TTL response cache

- **`ResponseCache.__init__`** — stores the TTL, an in-memory `dict`, hit/miss counters, and a `threading.RLock` for thread safety (FastAPI offloads work to threads).
- **`_make_key(query, thread_id)`** — normalises both the query and thread (lowercase + strip) and returns a SHA-256 hash of `"{thread}:{query}"`. Normalisation means `"What is Python?"` and `"what is python?"` hit the same entry; including the thread keeps conversations isolated.
- **`get(query, thread_id)`** — under the lock, returns the cached response if present and within TTL (incrementing hits); deletes expired entries; counts a miss and returns `None` otherwise.
- **`set(query, response, thread_id)`** — stores the response with a `time.time()` timestamp and the original query/thread for debugging.
- **`stats` (property)** — returns hits, misses, a formatted hit-rate string, and the live entry count.

#### `app/monitoring.py` — logging + metrics

- **`JSONFormatter`** — a `logging.Formatter` that emits each log record as a JSON line (timestamp, level, message, module, function), merging in any `record.extra_data` dict. This makes logs ingestible by ELK/Datadog.
- **`get_logger(name)`** — returns a singleton logger configured with the JSON formatter on a stream handler at INFO level; guards against adding duplicate handlers on repeated calls.
- **`MetricsCollector`**
  - **`reset` / `__init__`** — initialise all counters: requests, errors, latency list, token totals, cache hits/misses, rate-limit events, provider failures, and the three RAG counters (`rag_retrievals`, `rag_chunks_used_total`, `rag_fallbacks`).
  - **`record_request(...)`** — the per-request update: bumps totals, appends latency, accumulates tokens, and counts a cache hit or miss.
  - **`record_rag_retrieval(chunks_used)`** — called once per request where RAG context was injected; tracks count and cumulative chunks (for the average).
  - **`record_rag_fallback`** — counts a request where retrieval failed and the bare query was used.
  - **`record_rate_limit` / `record_provider_failure`** — simple counters.
  - **`increment(name)`** — a generic counter bump used by the exception handlers; maps known names to their methods, allows incrementing any integer attribute, and raises on unknown/non-integer metrics.
  - **`summary` (property)** — computes derived stats on read: mean/min/max latency, a p95 via index into the sorted list, success rate, cache hit rate, RAG average chunks, and returns everything as one dict. Guards every division against empty data.
- **`RequestTimer`** — a context manager; `__enter__` records `perf_counter()`, `__exit__` stores `elapsed_ms`. Used as `with RequestTimer() as timer:` to wall-clock a request.

#### `app/agent.py` — the LangGraph agent

- **`AgentState(TypedDict)`** — the graph's shared state: `messages` (annotated with the `add_messages` reducer so each node's returned messages are *appended* rather than overwriting), an `error` string, a `retry_count`, and `model_used`.
- **`ProductionAgent.__init__`** — builds two `ChatOllama` clients (primary + fallback) with `temperature=0`, a 30 s timeout, and `max_retries=0` (the graph handles retries, not the client). Stores `max_retries`, creates an in-memory `MemorySaver` checkpointer (per-thread conversation memory), and compiles the graph.
- **`_build_graph`** — defines the state machine via nested node functions:
  - **`process_message`** — invokes the primary LLM; on success returns the response + `model_used="primary"`; on exception returns the error and an incremented `retry_count`.
  - **`try_fallback`** — same, but with the fallback LLM and `model_used="fallback"`.
  - **`handle_error`** — returns a fixed, friendly apology `AIMessage` (no LLM call) and `model_used="error_handler"`.
  - **`route_after_process`** — conditional router: `"done"` if no error, `"fallback"` if retries remain, else `"error"`.
  - **`route_after_fallback`** — `"done"` on success, else `"error"`.
  - The graph wires `START → process`, conditional edges from `process` and `fallback`, and `error → END`, then compiles with the checkpointer.
- **`invoke(message, thread_id)`** — synchronous entry point. Seeds the initial state with a `HumanMessage`, runs the graph under the given `thread_id` (so memory persists across turns), and returns `{response, model_used, error}` extracted from the final state. Decorated `@traceable` for LangSmith.
- **`astream(message, thread_id)`** — async token-streaming variant. Streams the graph in `stream_mode="messages"`, yielding `{"type":"token", ...}` for each `AIMessageChunk`, then reads the finished graph state and yields one `{"type":"final", ...}`. The docstring notes the error-handler node produces no tokens, so callers must always render the final event.

#### `app/main.py` — FastAPI application

The wiring that turns everything above into an HTTP service.

- **Imports & globals** — pulls in FastAPI, slowapi (rate limiting), LangSmith, the app modules, and the four RAG classes (aliasing `LanceRetriever` as `HybridRetriever`). Module-level singletons (`security`, `cache`, `metrics`, `agent`, `rag_retriever`, `rag_context_builder`) are declared `None` and populated at startup.
- **`lifespan(app)`** — the async startup/shutdown context manager. On startup it instantiates the security pipeline, cache, metrics, and agent, then (if `rag_enabled`) builds the embedder + retriever, calls `retriever.connect()`, and builds the context builder — all inside a `try/except` so a RAG failure logs an error but does **not** block the API from starting. After `yield` (shutdown) it logs the metrics summary and closes the retriever.
- **App construction** — creates the slowapi `Limiter` keyed by client IP, the `FastAPI` app with the lifespan, attaches the limiter to `app.state`, and adds CORS middleware reading the allowed origins from settings.
- **Exception handlers** — four `@app.exception_handler`s map errors to the uniform `ErrorResponse`: `RateLimitExceeded` → 429 (and bumps the metric), `HTTPException` → its own status, `RequestValidationError` → 422, and a catch-all `Exception` → 500. Each logs structured context.
- **`root()` (`GET /`)** — returns the app name, version, and an endpoint index.
- **`health()` (`GET /health`)** — builds a `checks` dict (each component `is not None`, including `rag_retriever`) and reports `"healthy"` only if all are up, else `"starting"`.
- **`readiness()` (`GET /ready`)** — calls `health()` and raises 503 unless fully healthy — the Kubernetes-style readiness probe.
- **`_api_key_matches(provided, expected)`** — constant-time comparison via `secrets.compare_digest`; an empty/missing key never matches (prevents timing attacks and accidental open access).
- **`_require_admin_key(x_api_key)`** — enforces `ADMIN_API_KEY` on operational endpoints *only when it's configured*.
- **`get_metrics()` (`GET /metrics`)** — admin-gated; pulls the collector summary, computes error rate, and returns a `MetricResponse` including the RAG counters.
- **`cache_stats()` (`GET /cache/stats`)** — admin-gated; returns `cache.stats`.
- **`chat()` (`POST /chat`)** — the core endpoint, rate-limited and traced. The whole body runs inside a `RequestTimer`:
  1. **Security** — `check_input`; if blocked, log, count an error, and raise 400.
  2. **Cache lookup** — keyed on the *cleaned, pre-RAG* message; a hit returns immediately with `model_used="cache"` and empty `rag_sources`.
  3. **RAG retrieval + augmentation** — inside a `try/except`: offloads the blocking retrieve to `asyncio.to_thread`, builds the augmented prompt via the context builder, constructs the `RAGSource` list (preview only), and records the retrieval. Any exception logs a warning, records a fallback, and reverts to the bare query — retrieval never breaks chat.
  4. **Agent invoke** — also via `asyncio.to_thread`; on failure records a provider failure + error and raises 500.
  5. **Output validation** — `check_output` masks PII / blocks harmful text.
  6. **Cache store** — caches the validated response (unless it was blocked), tolerating cache-write failures.
  7. **Metrics + response** — estimates token counts (`words × 1.3`), records the request, logs completion, and returns the `ChatResponse` with `rag_sources`.
- **`_sse(event, data)`** — formats one Server-Sent Event frame (`event:`/`data:` lines).
- **`chat_stream()` (`POST /chat/stream`)** — the SSE variant. Runs input security *before* streaming (so a block is a clean HTTP 400), then returns a `StreamingResponse` whose `event_stream()` generator: replays cache hits as a single token + `done`; runs the same graceful RAG retrieval and emits a `sources` event; streams agent tokens as `token` events via `agent.astream`; validates the *complete* text once (since PII/harm filtering applies to the whole response, not partial tokens), caches it, records metrics, and emits a final `done` event carrying the authoritative validated text. The response sets `Cache-Control: no-cache` and `X-Accel-Buffering: no` to defeat proxy buffering.
- **`ingest_document()` (`POST /ingest`)** — admin document ingestion. Returns 503 if `RAG_INGEST_API_KEY` is unset (so the store can't be poisoned anonymously), 401 on a bad key, and 503 if RAG isn't initialised. Otherwise builds an embedder + `DocumentIngestionPipeline` and runs `ingest_text` off the event loop, returning an `IngestResponse`.

### RAG subsystem — `app/rag/`

#### `app/rag/chunker.py` — semantic chunking

Splits raw text at *natural* boundaries instead of fixed token counts.

- **`ChunkBoundary` (dataclass)** — a `(start, end, boundary_type)` record (currently informational).
- **`SemanticChunker.__init__`** — stores min/max chunk sizes and overlap (chars), and compiles three boundary regexes: blank-line paragraph breaks, Markdown headers, and sentence endings (`. ! ?` followed by a capital).
- **`find_boundaries(text)`** — the public method: finds natural breaks, converts them to size-constrained spans, then adds overlap. Returns a list of `(start, end)` char pairs.
- **`_find_natural_breaks(text)`** — collects break offsets from all three patterns into a sorted set.
- **`_breaks_to_spans(text, breaks)`** — walks the breaks turning them into spans: skips breaks that would make a chunk smaller than `min_chunk` (accumulates instead), force-splits anything larger than `max_chunk`, and appends a final tail span.
- **`_add_overlap(text, spans)`** — for every span after the first, pulls `start` back by `overlap` chars and snaps to the nearest word boundary, so adjacent chunks share context (improves retrieval continuity).

#### `app/rag/embedder.py` — contextual chunk embeddings

- **`ChunkEmbedding` (dataclass)** — the embedded chunk: text, vector, char span, `doc_id`, metadata, and an estimated `token_count`.
- **`LateChunkingEmbedder.__init__`** — stores the Ollama model name, base URL, and a max-document-token cap.
- **`_truncate(text)`** — caps input length (≈ 4 chars/token) so requests stay within model limits.
- **`_embed_single(text)`** — POSTs to Ollama's `/api/embed` (not the legacy `/api/embeddings`, which returns *unnormalised* vectors that would dominate the blend) and returns one `float32` vector.
- **`embed_query(query)`** — embeds a retrieval query with the `search_query:` task prefix that `nomic-embed-text` expects, then L2-normalises it so it's comparable to stored chunk vectors.
- **`_embed_batch(texts, batch_size)`** — truncates and embeds a list of texts in batches (Ollama rejects empty inputs and chokes on huge payloads).
- **`embed_document_with_chunks(text, chunk_boundaries, doc_id, metadata)`** — the core routine. Embeds the whole document once (`search_document:` prefix); drops empty/whitespace chunks; for each chunk builds a *contextualised* input string with up to 512 chars of preceding context as a prefix; batch-embeds them; then **blends** each chunk vector `0.8 * chunk + 0.2 * document`, re-normalises, and returns `ChunkEmbedding`s carrying the context-window size in metadata. (The README's limitations note clarifies this is "contextual chunk embedding", not token-level late chunking.)

#### `app/rag/retriever.py` — LanceDB hybrid retriever

- **Module header & `_COL_*` constants** — explains the choice of LanceDB (embedded, Arrow-native, built-in FTS, persistent) and centralises the table's column names to avoid magic strings.
- **`RetrievedChunk` (dataclass)** — a fused result: text, doc, span, final RRF `score`, the `dense_rank`/`sparse_rank` (None if absent from that backend), and metadata.
- **`LanceRetriever.__init__`** — stores db path, embedder, `top_k`, the dense/sparse weight split (`sparse = 1 - dense`), the RRF `k` constant, and ANN search params (`nprobes`, `refine_factor`). Connection handles start `None`.
- **`connect()`** — imports lancedb/pyarrow (with a helpful error if missing), opens/creates the DB dir, defines the 8-column Arrow schema (note the `embedding` column is a fixed 768-float list), and either opens the existing `chunks` table (assuming the FTS index persisted) or creates it.
- **`close()`** — drops the table/db references.
- **`add_chunks(chunks)`** — upserts: builds row dicts (deterministic `id` per `doc_id:start:end`, metadata JSON-encoded) and runs a LanceDB `merge_insert` so re-ingesting a document overwrites rather than duplicates, then rebuilds the FTS index.
- **`delete_document(doc_id)`** — validates the id, deletes matching rows via a where clause, rebuilds FTS if anything was removed, returns the count.
- **`count()`** — total stored rows (0 if not connected).
- **`retrieve(query, top_k, doc_id_filter)`** — the public hybrid search: embeds the query, runs dense + sparse searches each over `k*3` candidates, fuses with RRF, and returns the top-`k` as `RetrievedChunk`s. Returns `[]` on an empty table.
- **`_dense_search(query_vec, n, filter)`** — vector ANN search with cosine metric, `nprobes`/`refine_factor` tuning, optional pre-filter by doc; converts LanceDB cosine *distance* (∈ [0,2]) to a similarity, tags results `source="dense"`.
- **`_sparse_search(query, n, filter)`** — BM25 full-text search; silently returns `[]` if the FTS index isn't built or the query fails (dense-only fallback).
- **`_rrf_fuse(dense, sparse)`** — Reciprocal Rank Fusion: each item's score is `Σ weight / (rank + k)` summed across the two ranked lists, with `k=60` damping high ranks (the paper's default). Tracks each item's rank in both lists and returns results sorted by descending fused score.
- **`_rebuild_fts_index()`** — (re)creates the FTS index on the text column after every write; logs and degrades gracefully on failure.
- **`create_ann_index(...)`** — builds an IVF-PQ vector index for scale (>~5 000 rows); meant to be run from a script after bulk ingestion, not automatically.
- **`_assert_connected()`** — guards every operation with a clear error if `connect()` wasn't called.
- **Module helpers** — `_safe_doc_id` rejects doc ids that could break out of the SQL-style `where` clause (injection guard), `_chunk_id` builds the deterministic MD5 row id, `_to_retrieved` maps a raw fused dict into a `RetrievedChunk`.

#### `app/rag/context_builder.py` — prompt augmentation

- **`CONTEXT_TEMPLATE`** — the system-style prompt that frames retrieved text as the assistant's own knowledge and forbids it from mentioning "context"/"sources"/"documents", with a placeholder for the context blocks and the user query.
- **`ContextBuilder.__init__`** — stores the char budget and the minimum RRF score threshold.
- **`build_prompt(query, retrieved_chunks)`** — iterates chunks in score order, skips any below the threshold, appends each chunk's text until the `max_context_chars` budget is reached (then stops), and either formats the template with the assembled blocks or — if nothing qualified — returns the bare query unaugmented. Returns `(augmented_prompt, used_chunks)`. The comment explains why no per-source labels go into the prompt: labels bait the model into citing them, whereas attribution should reach the client via `rag_sources` only.

#### `app/rag/ingestion.py` — ingestion pipeline

- **`IngestionResult` (dataclass)** — outcome of an ingest: doc id, chunks indexed, elapsed seconds, success flag, errors.
- **`DocumentIngestionPipeline.__init__`** — holds a retriever, and a chunker + embedder (defaulting to fresh instances).
- **`ingest_text(text, doc_id, metadata)`** — the end-to-end path: generate a UUID doc id if none given, find boundaries, embed the chunks, add them to the retriever, and return a success `IngestionResult`; on any exception it captures the error and returns a failure result (chunks_indexed=0) instead of raising.
- **`ingest_file(path, metadata)`** — reads a UTF-8 file and ingests it with `doc_id = filename stem` and the source path in metadata.
- **`ingest_directory(directory, glob)`** — globs files (default `**/*.txt`) and ingests each, returning a list of results.

### Scripts — `scripts/`

#### `scripts/ingest_docs.py` — bulk document ingestion

- **`_table_to_markdown(table)`** — converts a pdfplumber-extracted table (list of rows) into a Markdown table, replacing `None` cells with empty strings.
- **`_clean_layout_text(text)`** — collapses the multi-space runs that `extract_text(layout=True)` inserts to mimic page layout (otherwise they'd create near-empty noise chunks), right-strips lines, and collapses 3+ blank lines.
- **`extract_text(path)`** — for `.txt` just reads the file; for `.pdf` opens it with pdfplumber and, per page, extracts cleaned text plus any tables rendered as Markdown, joining everything.
- **`main()`** — builds the embedder/retriever from settings, connects, builds the pipeline, then ingests every `.pdf`/`.txt` under `documents/`, printing an `OK/FAIL` line with chunk count and timing for each, and closes the retriever. Guarded by `if __name__ == "__main__"`.

#### `scripts/check_ingestion.py` — verify store contents

- **`main()`** — connects a retriever, prints the total chunk count (early-exits if empty), then loads all rows and groups them by `doc_id` (using `to_list` to avoid a pandas dependency), and prints a per-document table of chunk count, average token count, and character coverage span. Useful sanity check after ingestion.

### Tests — `tests/`

The suite is mock-driven: real LLMs, LanceDB, and Ollama are never called, so tests are fast and deterministic.

- **`conftest.py`** — sets dummy env vars (so importing the app doesn't fail on required keys) and provides the shared `test_settings` fixture (a `SimpleNamespace` with a very high rate limit to effectively disable throttling).
- **`test_agent.py`** — `FakeChatOllama` records calls and lets a test queue up scripted responses or errors. The `patched_agent` fixture monkeypatches `ChatOllama` and `get_settings`, and `invoke_without_trace` unwraps the `@traceable` decorator. Tests assert: the configured models are used, primary success skips fallback, primary failure routes to fallback, and total failure yields the graceful error message.
- **`test_api.py`** — uses FastAPI's `TestClient` with a `FakeAgent` and `install_components` (monkeypatches the module singletons). Covers the root endpoint, health/ready in both starting and healthy states, the metrics and cache-stats endpoints, and the `/chat` flow: agent invocation + output PII masking + cache write, cache hits skipping the agent, injection blocking (400), malformed JSON (422), and provider failures (500).
- **`test_cache.py`** — exercises `ResponseCache` directly: misses, query/thread normalisation, per-thread isolation, TTL expiry, and concurrent reads/writes via a `ThreadPoolExecutor` (proving the lock works).
- **`test_logging.py`** — verifies the JSON formatter emits structured fields, the logger is a reused singleton with one handler, the metrics summary aggregates correctly, `increment` handles known/unknown counters, and `RequestTimer` measures elapsed time.
- **`test_sanitizer.py`** — parametrised: a list of benign prompts must pass and a long list of injection attempts must be blocked.
- **`test_security.py`** — unit tests for each security class: injection blocking, delimiter/brace cleaning, multi-type PII detection and masking, output PII masking + warnings, harmful-content blocking, and the end-to-end `SecurityPipeline`.
- **`test_performance.py`** — load/SLO-flavoured tests (with `FakeAgent` latency): cache hits are fast, processing time is recorded, sequential/concurrent throughput, cache memory stays bounded, blocked requests fail fast, and latency stays within conservative SLOs. Many assertions are lenient to tolerate the test client's rate limiting.
- **`test_production_integration.py`** — broader end-to-end coverage of `/chat`, `/metrics`, `/health`, concurrency, error handling (including a `FailingCache` proving cache-write errors don't crash the response), rate-limit 429s, and response-format guarantees.

### Frontend — `frontend/`

A Vite + React + TypeScript + shadcn/ui chat client.

- **`src/lib/api.ts`** — the API client.
  - **`API_BASE`** — reads `VITE_API_BASE` (baked at build time), defaulting to `http://127.0.0.1:8001`.
  - **`RAGSource` / `ChatResponse`** — TypeScript mirrors of the backend models.
  - **`sendChat(message, threadId)`** — non-streaming POST to `/chat`; throws with the server's error message on a non-OK response.
  - **`StreamCallbacks`** — the `onSources`/`onToken`/`onDone`/`onError` callback contract; the doc comment stresses that `onDone`'s `response` is authoritative (it reflects PII masking / blocking) and must replace the streamed text.
  - **`streamChat(message, threadId, callbacks)`** — POSTs to `/chat/stream`, reads the response body as a stream, buffers bytes, splits on the SSE frame delimiter (`\n\n`), and `dispatch()` parses each frame's `event:`/`data:` lines and routes to the right callback.
- **`src/main.tsx`** — the entry point: mounts `<App>` inside `<ThemeProvider>` and React `<StrictMode>` on the `#root` element.
- **`src/App.tsx`** — the chat UI.
  - **`Message` (interface)** — local message shape (id, role, text, optional response meta and sources).
  - **`SourceBadge`** — renders a hover card per retrieved source showing doc id, score, char span, dense/sparse ranks, and the preview text.
  - **`MessageBubble`** — renders one user/assistant bubble, the model/timing meta line, and the source badges.
  - **`App`** — holds state (`messages`, `input`, `pending`, a stable per-session `threadId`, a bottom-scroll ref, an id counter). `handleSend` optimistically appends the user message and an empty assistant message, then calls `streamChat`: `onToken` appends deltas, `onDone` replaces the bubble with the authoritative validated text + meta + sources, `onError` toasts and removes the placeholder. `handleKeyDown` sends on Enter (Shift+Enter for newline). The JSX lays out a card with a scrollable message area (with an empty state), a thinking spinner, and the input group + send button.
- **`src/components/theme-provider.tsx`** — a from-scratch light/dark/system theme context. Persists the choice in `localStorage`, resolves `system` via `prefers-color-scheme`, applies the theme by toggling the `light`/`dark` class on `<html>` (temporarily disabling CSS transitions to avoid a flash), listens for OS theme changes and cross-tab `storage` events, and binds the `d` key to toggle the theme (ignoring editable targets and modifier combos). `useTheme` is the consumer hook.
- **`src/lib/utils.ts`** — the standard shadcn `cn()` helper merging class names via `clsx` + `tailwind-merge`.
- **`src/components/ui/*`** — generated shadcn/ui primitives (badge, button, card, empty, hover-card, input-group, input, scroll-area, sonner toaster, spinner, textarea). These are styled wrappers over Radix/HTML elements using `cn()` and `class-variance-authority`; they aren't application logic and are used as-is.
- **`vite.config.ts`** — Vite config enabling the React and Tailwind plugins and the `@ → ./src` import alias.
- **`nginx.conf`** — production static-serving config: gzip, an SPA fallback (`try_files … /index.html`) so client routes resolve, and a 1-year immutable cache on hashed `/assets/`.

### Build & infrastructure

- **`pyproject.toml`** — project metadata, Python ≥ 3.12, the runtime dependency pins (FastAPI, LanceDB, langchain-ollama, langgraph, langsmith, numpy, pdfplumber, pyarrow, pydantic-settings, slowapi, uvicorn), the setuptools build backend (packaging only `app*`), and a dev group (httpx, pytest).
- **`Dockerfile`** (backend) — multi-step single-stage build on `python:3.12-slim`: sets uv env vars, installs `wget`/CA certs, installs `uv`, copies only `pyproject.toml`+`uv.lock` first and runs `uv sync --frozen --no-dev --no-install-project` (so the dependency layer is cached and only invalidated when the lock changes), then copies `app/` and `scripts/`, creates writable LanceDB/documents dirs, drops to a non-root `appuser`, exposes 8001, adds a `/health` healthcheck, and runs uvicorn.
- **`frontend/Dockerfile`** — two stages: a `node:22-alpine` build stage that `npm ci`s, bakes `VITE_API_BASE` (a build arg, since Vite inlines env at build time), and `npm run build`s; then an `nginx:alpine` serve stage that copies `nginx.conf` and the built `dist/`, exposes 80, and healthchecks via `wget`.
- **`docker-compose.yml`** — three services: **ollama** (bound to loopback only, with a model-cache volume, keep-alive, and an `ollama ps` healthcheck), **agent-api** (built from the backend Dockerfile or pulled via the `AGENT_API_IMAGE` override, talking to Ollama over the internal network, persisting LanceDB in a named volume, mounting `documents/` read-only, gated on Ollama being healthy), and **frontend** (built with `VITE_API_BASE` pointed at the host-published API, served on `5174` to match the CORS allowlist). `PUBLIC_HOST` lets the same compose file work locally and on EC2.
- **`Jenkinsfile`** — the CI/CD pipeline. A parallel **Test & lint** stage runs backend `pytest` (in a uv image, caching the uv dir) and frontend `npm ci/lint/typecheck/build` (in a node image). **Docker: build images** builds both images, baking the EC2 public host into the frontend bundle. **Docker: push to ECR** and **Deploy** run only on `master` when `AWS_ACCOUNT` is set: they authenticate to ECR, ensure repos exist, push the commit-tagged + `latest` images, then on the EC2 host pull and `docker compose up -d --no-build` using the ECR image overrides. The `post` block reports failures and prunes old layers (keeping recent ones as build cache).
- **`.env.example`** — a template of every environment variable consumed by `Settings`, to be copied to `.env` and filled in.
