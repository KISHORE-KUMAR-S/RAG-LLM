# ProductionRAG-LLM Project Wiki

ProductionRAG-LLM is a production-style FastAPI service for running a LangGraph chat agent with local Ollama models, request security checks, response validation, in-memory caching, rate limiting, structured logging, metrics, and LangSmith tracing.

The project is organized as a small backend API. The main runtime entrypoint is `app/main.py`; the agent graph lives in `app/agent.py`; security, cache, metrics, config, and response models are split into focused modules under `app/`.

## Project Overview

### Core Purpose

This project exposes a chat API that accepts user messages, protects the LLM from unsafe input, routes safe messages through a LangGraph agent, validates output before returning it, and records operational metrics.

The service is built for these concerns:

- Safe request handling: prompt-injection filtering and PII masking before the message reaches the LLM.
- Safer response handling: PII leakage masking and harmful-output blocking before returning to the client.
- Stateful LLM orchestration: LangGraph graph with primary model, fallback model, graceful error node, and thread-aware memory checkpointer.
- Performance: thread-aware TTL cache for repeated requests.
- Operations: health, readiness, metrics, cache stats, structured JSON logs, rate limiting, and global exception handlers.

### Main Runtime Flow

1. Client sends `POST /chat` with `message` and `thread_id`.
2. `SecurityPipeline.check_input()` blocks prompt-injection attempts and masks PII.
3. `ResponseCache.get()` checks for a cached answer using both cleaned message and `thread_id`.
4. `ProductionAgent.invoke()` runs the LangGraph graph if cache misses.
5. `SecurityPipeline.check_output()` masks PII and blocks harmful content.
6. Safe response is cached.
7. Metrics and logs are updated.
8. Client receives a `ChatResponse`.

### API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | API index with available endpoint paths. |
| `GET` | `/health` | Reports component health: security, cache, metrics, agent. |
| `GET` | `/ready` | Returns `200` only when startup initialized all runtime components. |
| `GET` | `/metrics` | Returns aggregate request, error, latency, token, and cache metrics. |
| `GET` | `/cache/stats` | Returns cache hit/miss and entry stats. |
| `POST` | `/chat` | Main LLM chat endpoint. |

### Example Requests

PowerShell:

```powershell
$body = @{
  message = "What is LangGraph?"
  thread_id = "demo-1"
} | ConvertTo-Json -Compress

Invoke-RestMethod `
  -Uri "http://localhost:8080/chat" `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

Command Prompt:

```bat
curl.exe -s -X POST http://localhost:8080/chat -H "Content-Type: application/json" -d "{\"message\":\"What is LangGraph?\",\"thread_id\":\"demo-1\"}"
```

Health check:

```powershell
curl.exe -s http://localhost:8080/health
```

Run server:

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8080
```

## Version History

### GitHub / Git Activity Summary

Remote repository:

```text
origin  https://github.com/KISHORE-KUMAR-S/ProductionRAG-LLM.git
```

Local Git history shows pushes/commits on `master`. Pull request metadata is not present in the local clone, so this wiki cannot truthfully list PR numbers or review activity. The available activity is commit-based.

| Commit | Date | Summary |
|---|---:|---|
| `ab3328f` | 2026-06-06 | Refactored `ProductionAgent` and `ResponseCache` for thread safety and model configuration; added main FastAPI app with enhanced error handling and metrics collection. |
| `1734f8b` | 2026-06-03 | Updated environment variable keys for LangChain in `.env.example` and `config.py`. |
| `f655c08` | 2026-06-03 | Implemented `ProductionAgent` with error handling, retry logic, and testing framework. |
| `67273eb` | 2026-06-03 | Fixed LangChain project name and added structured logging plus metrics collection. |
| `8eab636` | 2026-06-03 | Implemented in-memory response cache with TTL and performance statistics. |
| `582d7ce` | 2026-06-03 | Added input sanitizer and prompt-injection detection tests. |
| `f894972` | 2026-06-03 | Added centralized configuration and API request/response models. |
| `c293624` | 2026-06-03 | Added initial project structure and environment configuration. |
| `20d604f` | 2026-06-03 | Refactored code structure for readability and maintainability. |

### Evolution By Feature

- Initial structure: package layout, environment configuration, and project metadata.
- API models/config: Pydantic request/response models and centralized settings.
- Security: prompt-injection sanitizer, PII detector, output validator, and full security pipeline.
- Cache: TTL-based response cache with hit/miss stats.
- Observability: JSON logs, metrics collector, latency timer, and LangSmith traces.
- Agent: LangGraph graph using Ollama, fallback path, graceful error handling, and thread memory.
- API shell: FastAPI app with lifecycle initialization, rate limiting, global error handling, health, metrics, cache stats, readiness, and chat endpoint.

## Code Documentation

This section documents each source file by line range and explains the purpose of each segment. Line numbers reflect the current repository state.

### `app/main.py`

| Lines | Purpose |
|---:|---|
| 1 | Imports `asynccontextmanager` to define FastAPI startup/shutdown lifecycle. |
| 3-5 | Imports FastAPI app primitives, HTTP exceptions, validation exceptions, and JSON responses. |
| 6-8 | Imports SlowAPI rate limiter, client IP resolver, and rate-limit exception type. |
| 9-10 | Imports LangSmith tracing decorator and dotenv loader. |
| 12-18 | Imports local config, Pydantic models, security pipeline, cache, monitoring utilities, and LangGraph agent. |
| 20 | Loads `.env` values into process environment. |
| 22-26 | Defines global runtime singletons: security, cache, metrics, agent, and logger. |
| 30-57 | Defines `lifespan()`: loads settings, logs startup, initializes all runtime components, yields while app runs, logs metrics summary on shutdown. |
| 60-61 | Creates SlowAPI limiter using remote client address. |
| 64-69 | Creates FastAPI application with title, description, version, and lifespan hook. |
| 71 | Attaches limiter to `app.state` for SlowAPI integration. |
| 74-95 | Handles `RateLimitExceeded`: logs client/path, increments rate-limit metric, returns `429` with `ErrorResponse`. |
| 97-117 | Handles `HTTPException`: logs path/status/detail and normalizes response shape. |
| 119-141 | Handles request validation failures, including malformed JSON, with `422` and `ErrorResponse`. |
| 143-164 | Handles unexpected exceptions with logging, error metrics, and `500` response. |
| 167-180 | `GET /`: returns API name, version, and endpoint index. |
| 182-198 | `GET /health`: checks runtime component initialization and returns `HealthResponse`. |
| 200-209 | `GET /ready`: returns readiness only when health status is healthy; otherwise `503`. |
| 211-237 | `GET /metrics`: builds `MetricResponse` from `MetricsCollector.summary`. |
| 239-248 | `GET /cache/stats`: returns cache hit/miss/entry statistics. |
| 250-253 | Declares `POST /chat`, applies rate limit, and enables LangSmith tracing. |
| 254-264 | Documents chat processing flow. |
| 266-267 | Starts request latency timer and security note list. |
| 269-284 | Runs input security; blocked input logs warning, records error metric, and returns `400`. |
| 286-300 | Checks thread-aware cache; cache hit records metrics and returns cached `ChatResponse`. |
| 302-315 | Invokes LangGraph agent; provider failure logs, records metrics, and returns `500`. |
| 317-322 | Extracts agent response and validates output security. |
| 324-332 | Caches safe validated response; cache write errors are logged but do not break response. |
| 334-343 | Estimates token counts and records request metrics. |
| 345-349 | Logs security notes if masking/blocking happened. |
| 351-355 | Logs successful request completion with thread, model, and latency. |
| 357-363 | Returns final `ChatResponse`. |

### `app/agent.py`

| Lines | Purpose |
|---:|---|
| 1-8 | Imports typing, LangGraph graph primitives, message reducer, memory checkpointer, Ollama chat model, message types, and tracing. |
| 10 | Imports application settings. |
| 12-21 | Defines `AgentState`, the graph state containing messages, error status, retry count, and model label. |
| 23-29 | Documents `ProductionAgent` purpose: fallback, error handling, tracing. |
| 31-50 | Initializes settings, primary Ollama model, fallback Ollama model, max retries, in-memory checkpointer, and compiled graph. |
| 52-53 | Starts graph construction method. |
| 55-69 | Defines primary model node; success returns model response, failure stores error and increments retry count. |
| 71-85 | Defines fallback node using fallback model with same success/failure shape. |
| 87-97 | Defines error node returning a graceful assistant message. |
| 99-106 | Routes after primary node: done, fallback, or error depending on state. |
| 108-113 | Routes after fallback node: done or error. |
| 115-120 | Creates `StateGraph` and registers nodes. |
| 122-135 | Adds graph edges and conditional routing. |
| 137 | Compiles graph with `MemorySaver` checkpointer. |
| 139-160 | `invoke()` wraps a user message as `HumanMessage`, passes `thread_id` into LangGraph config, and returns response/model/error dict. |

### `app/security.py`

| Lines | Purpose |
|---:|---|
| 1-3 | Imports regex support, optional typing, and LangSmith tracing. |
| 5-79 | Defines prompt-injection regex patterns covering instruction override, prompt extraction, role switching, jailbreaks, delimiters, exfiltration, tool abuse, XML tags, and common attack phrases. |
| 81-85 | Compiles injection regexes case-insensitively once during `InputSanitizer` initialization. |
| 87-95 | `check()` scans input and returns `(False, reason)` when any injection pattern matches. |
| 97-102 | `clean()` removes repeated delimiters and spaces template braces before trimming. |
| 104-108 | Documents `PIIDetector` for input and output use. |
| 110-201 | Defines PII regexes for email, phone, IPs, URLs, cards, SSNs, passports, Aadhaar, PAN, UPI, bank data, IFSC, MAC, JWTs, cloud/API tokens, private keys, bearer tokens, and connection strings. |
| 203-225 | Maps each PII type to a redaction marker. |
| 227-234 | `detect()` returns every matching PII category found in the text. |
| 236-241 | `mask()` replaces detected sensitive values with redaction markers. |
| 243-247 | Documents output validation purpose. |
| 249-275 | Defines harmful-output regexes for explicit violence, explosives, malware, fraud, self-harm, and weapon construction. |
| 277-278 | Creates a PII detector for output validation. |
| 280-300 | `validate()` masks output PII, blocks harmful content, and returns cleaned output plus warnings. |
| 302-311 | `SecurityPipeline` wires sanitizer, PII detector, and output validator together. |
| 314-337 | `check_input()` blocks injection, cleans text, masks PII before LLM, and returns security notes. |
| 339-346 | `check_output()` delegates final response validation. |

### `app/cache.py`

| Lines | Purpose |
|---:|---|
| 1-4 | Imports SHA hashing, reentrant lock, time, and optional typing. |
| 6-14 | Documents in-memory TTL cache and notes Redis as production replacement. |
| 16-21 | Initializes TTL, cache dict, hit/miss counters, and lock. |
| 23-27 | Builds SHA-256 cache key from normalized `thread_id` and query. |
| 30-50 | `get()` locks cache, returns unexpired hit, deletes expired entry, and records misses. |
| 52-61 | `set()` locks cache and stores response, timestamp, original query, and thread ID. |
| 63-75 | `stats` returns hit/miss counts, hit rate, and number of cached entries. |

### `app/monitoring.py`

| Lines | Purpose |
|---:|---|
| 1-6 | Imports logging, JSON, time, datetime, and typing utilities. Some imports are duplicated later and can be cleaned up. |
| 8-23 | `JSONFormatter` formats logs as JSON with timestamp, level, message, module, function, and optional `extra_data`. |
| 25-35 | `get_logger()` creates or reuses a named logger with JSON formatting. |
| 37-40 | Duplicate imports for time/statistics/wraps/typing; only `statistics` is newly needed here. |
| 43-45 | `MetricsCollector` initializes counters through `reset()`. |
| 47-60 | `reset()` clears request, error, latency, token, cache, rate-limit, and provider-failure counters. |
| 62-83 | `record_request()` records request count, error count, latency, token estimates, and cache hit/miss. |
| 85-89 | Records rate-limit and provider-failure counters. |
| 91-104 | Generic `increment()` supports exception handlers and named integer counters. |
| 106-156 | `summary` computes average/min/max/p95 latency, success rate, cache hit rate, token totals, and counter summary. |
| 158-166 | `RequestTimer` context manager measures elapsed milliseconds. |

### `app/models.py`

| Lines | Purpose |
|---:|---|
| 1-4 | Module docstring describes API model purpose. |
| 6-7 | Imports Pydantic model tools and timezone-aware datetime helpers. |
| 9-20 | `ChatRequest` validates incoming message length and optional `thread_id`. |
| 22-31 | `ChatResponse` defines output payload and UTC timestamp default. |
| 33-38 | `HealthResponse` defines health/readiness payload. |
| 40-48 | `MetricResponse` defines metrics endpoint payload. |
| 50-55 | `ErrorResponse` defines normalized error shape. |

### `app/config.py`

| Lines | Purpose |
|---:|---|
| 1-4 | Module docstring describes centralized settings. |
| 6-7 | Imports Pydantic settings and `lru_cache`. |
| 9-28 | `Settings` defines required/optional environment-backed values for LLM, LangSmith, app, cache, rate limit, and retry config. |
| 30-32 | `is_production` convenience property. |
| 34-37 | `get_settings()` caches settings so configuration is loaded once and reused. |

### Tests

The `tests/` directory currently contains script-style tests and demos rather than assertion-heavy pytest tests.

| File | Purpose |
|---|---|
| `tests/test_agent.py` | Creates `ProductionAgent`, invokes it with simple, multi-question, edge-case, and structure-validation examples. |
| `tests/test_cache.py` | Demonstrates cache miss, set, hit, normalization, stats, and TTL expiry behavior. |
| `tests/test_logging.py` | Exercises structured logging and metrics collector behavior. |
| `tests/test_sanitizer.py` | Runs many safe and unsafe prompt strings through `InputSanitizer`. |
| `tests/test_security.py` | Present but currently empty. |
| `tests/test_api.py` | Present but currently empty. |

## Dependencies

Dependencies are declared in `pyproject.toml`.

### Runtime Dependencies

| Dependency | Version Constraint | Role |
|---|---:|---|
| `fastapi` | `>=0.136.3` | Web framework for defining `/chat`, health, metrics, readiness, cache stats, validation, response models, and exception handlers. |
| `langchain-ollama` | `>=1.1.0` | Provides `ChatOllama`, the local model client used by primary and fallback LLM calls. |
| `langgraph` | `>=1.2.4` | Builds and compiles the agent state graph, conditional routing, message accumulation, and memory/checkpoint support. |
| `langsmith` | `>=0.8.8` | Adds tracing via `@traceable` around chat, agent invocation, and security checks. |
| `pydantic-settings` | `>=2.14.1` | Loads typed settings from environment variables and `.env`. |
| `python-dotenv` | `>=1.2.2` | Loads `.env` into environment at app startup. |
| `slowapi` | `>=0.1.9` | Adds request rate limiting and `RateLimitExceeded` exception handling. |
| `uvicorn` | `>=0.48.0` | ASGI server used to run the FastAPI app locally or in production. |

### Development Dependencies

| Dependency | Version Constraint | Role |
|---|---:|---|
| `httpx` | `>=0.28.1` | HTTP client commonly used by FastAPI/Starlette test clients and API tests. |
| `pytest` | `>=9.0.3` | Test runner for future assertion-based tests. Current tests are mostly executable scripts. |

### Standard Library Modules Used

| Module | Used In | Role |
|---|---|---|
| `contextlib.asynccontextmanager` | `app/main.py` | Defines FastAPI lifespan startup/shutdown flow. |
| `datetime`, `timezone` | `app/models.py`, `app/monitoring.py` | Creates UTC timestamps for responses and logs. |
| `functools.lru_cache` | `app/config.py` | Caches settings instance. |
| `hashlib` | `app/cache.py` | Builds stable SHA-256 cache keys. |
| `json` | `app/monitoring.py` | Serializes logs. |
| `logging` | `app/monitoring.py` | Creates structured logger. |
| `re` | `app/security.py` | Compiles security and PII regexes. |
| `statistics` | `app/monitoring.py` | Computes average latency. |
| `threading` | `app/cache.py` | Protects cache reads/writes with `RLock`. |
| `time` | `app/cache.py`, `app/monitoring.py` | TTL expiry and request timing. |
| `typing`, `typing_extensions` | Multiple files | Type hints and typed graph state. |

## Configuration

The app expects settings from environment variables or `.env`.

| Setting | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Required by `Settings` | Present in config, though current agent uses Ollama. |
| `PRIMARY_MODEL` | `llama3.2` | Ollama model used first. |
| `FALLBACK_MODEL` | `llama3.2` | Ollama model used if primary path fails. |
| `LANGCHAIN_TRACING_V2` | `true` | Enables LangSmith tracing behavior. |
| `LANGCHAIN_API_KEY` | Required by `Settings` | LangSmith API key. |
| `LANGCHAIN_PROJECT` | `production-rag-llm-api` | LangSmith project name. |
| `APP_ENV` | `development` | Environment label returned by health endpoint. |
| `LOG_LEVEL` | `INFO` | Intended logging level setting. |
| `RATE_LIMIT` | `20/minute` | SlowAPI limit applied to `/chat`. |
| `CACHE_TTL_SECONDS` | `300` | Cache expiry duration. |
| `MAX_RETRIES` | `3` | Retry/fallback routing threshold in agent graph. |

## Operational Notes

- `/chat` requires valid JSON. Windows PowerShell quoting can break inline JSON; use `Invoke-RestMethod` or `--data-binary @body.json`.
- Cache is in memory. It resets on process restart and is not shared across multiple API instances.
- LangGraph memory uses `MemorySaver`, also in memory. It is thread-aware through `thread_id` but not persistent across restarts.
- PII detection is regex-based and can overmatch numeric strings. Treat it as a protective layer, not a complete compliance system.
- `MetricsCollector` is in-memory and process-local.
- `app/monitoring.py` currently has duplicate imports; harmless, but cleanup-worthy.
- `tests/test_security.py` and `tests/test_api.py` are empty; API/security regression tests should be added before production use.

## Suggested Next Improvements

- Add assertion-based pytest coverage for `/chat`, `/health`, `/ready`, `/metrics`, and malformed JSON.
- Replace in-memory cache with Redis for multi-instance production deployments.
- Replace `MemorySaver` with persistent LangGraph checkpoint storage if conversation history must survive restarts.
- Add request IDs to every log and `ErrorResponse`.
- Add auth for `/metrics` and `/cache/stats` if deployed outside a private network.
- Remove unused or duplicate imports in `app/monitoring.py`.
