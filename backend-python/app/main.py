"""
Production LangGraph API — main FastAPI application.

RAG integration points (marked with # <<< RAG >>>):
  1. Lifespan: connect HybridRetriever, build ContextBuilder
  2. /chat:    retrieve → augment → agent.invoke → cache as normal
  3. /ingest:  admin endpoint for document ingestion (no rate-limit applied)
  4. /metrics: extended with RAG counters
  5. /health:  extended with rag_retriever check
"""
import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from langsmith import traceable
from dotenv import load_dotenv

from app.config import get_settings
from app.models import (
    ChatRequest, ChatResponse, HealthResponse, MetricResponse,
    ErrorResponse, RAGSource, IngestRequest, IngestResponse,
)
from app.security import SecurityPipeline
from app.cache import ResponseCache
from app.monitoring import get_logger, MetricsCollector, RequestTimer
from app.agent import ProductionAgent

# <<< RAG >>>
from app.rag.retriever import LanceRetriever as HybridRetriever
from app.rag.embedder import LateChunkingEmbedder
from app.rag.context_builder import ContextBuilder
from app.rag.ingestion import DocumentIngestionPipeline

load_dotenv()

# ── Global singletons ──────────────────────────────────────────────────────────
security: SecurityPipeline  = None
cache: ResponseCache        = None
metrics: MetricsCollector   = None
agent: ProductionAgent      = None
logger = get_logger()

# <<< RAG >>> singletons
rag_retriever: HybridRetriever   = None
rag_context_builder: ContextBuilder = None


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global security, cache, metrics, agent, rag_retriever, rag_context_builder

    settings = get_settings()

    logger.info("Starting production API...", extra={"extra_data": {
        "environment": settings.app_env,
        "primary_model": settings.primary_model,
        "rag_enabled": settings.rag_enabled,
        "rag_embed_model": settings.rag_embed_model,
        "rag_db_path": settings.rag_db_path,
    }})

    # Existing components
    security = SecurityPipeline()
    cache    = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    metrics  = MetricsCollector()
    agent    = ProductionAgent()

    # <<< RAG >>> — connect LanceDB and build context builder
    if settings.rag_enabled:
        try:
            embedder = LateChunkingEmbedder(
                ollama_base_url=settings.rag_ollama_url,
                model_name=settings.rag_embed_model,
            )
            rag_retriever = HybridRetriever(
                db_path=settings.rag_db_path,
                embedder=embedder,
                top_k=settings.rag_top_k,
                dense_weight=settings.rag_dense_weight,
            )
            rag_retriever.connect()

            rag_context_builder = ContextBuilder(
                max_context_chars=settings.rag_max_context_chars,
                min_score_threshold=settings.rag_min_score_threshold,
            )
            logger.info(
                "RAG initialised: %d chunks in store",
                rag_retriever.count(),
            )
        except Exception as exc:
            # RAG failure must not block API startup
            logger.error(
                "RAG init failed — running without RAG: %s", exc,
                extra={"extra_data": {"error": str(exc)}},
            )
            rag_retriever = None
            rag_context_builder = None

    logger.info("All components initialised. Ready to serve requests.")

    yield  # ── App is running ─────────────────────────────────────────────────

    # Shutdown
    logger.info("Shutting down...", extra={"extra_data": metrics.summary})
    if rag_retriever is not None:
        rag_retriever.close()


# ── FastAPI app ────────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Production LangGraph API",
    description="Production-ready chat API with RAG (LanceDB + nomic-embed-text), "
                "security, caching, and observability.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    # Origins come from CORS_ALLOW_ORIGINS (comma-separated). Defaults to the
    # local dev frontends; set it to your deployed URL in production.
    allow_origins=get_settings().cors_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Exception handlers ─────────────────────────────────────────────────────────

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.warning("Rate limit exceeded", extra={"extra_data": {
        "client_ip": get_remote_address(request),
        "path": request.url.path,
    }})
    if metrics:
        metrics.increment("rate_limit_exceeded")
    return JSONResponse(
        status_code=429,
        content=ErrorResponse(
            error="rate_limit_exceeded",
            message="Too many requests. Please try again later.",
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning("HTTP exception", extra={"extra_data": {
        "path": request.url.path,
        "status_code": exc.status_code,
        "detail": exc.detail,
    }})
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="http_error",
            message=str(exc.detail),
            detail=str(exc.detail),
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Request validation failed", extra={"extra_data": {
        "path": request.url.path,
        "errors": exc.errors(),
    }})
    if metrics:
        metrics.record_request(latency_ms=0, error=True)
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="validation_error",
            message="Request validation failed.",
            detail=str(exc.errors()),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception", extra={"extra_data": {
        "path": request.url.path,
        "error": str(exc),
    }})
    if metrics:
        metrics.record_request(latency_ms=0, error=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_server_error",
            message="An internal server error occurred.",
        ).model_dump(),
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": app.title,
        "version": app.version,
        "endpoints": {
            "chat":        "/chat",
            "health":      "/health",
            "readiness":   "/ready",
            "metrics":     "/metrics",
            "cache_stats": "/cache/stats",
            "ingest":      "/ingest",          # <<< RAG >>>
        },
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    settings = get_settings()
    checks = {
        "security":      security is not None,
        "cache":         cache is not None,
        "metrics":       metrics is not None,
        "agent":         agent is not None,
        "rag_retriever": rag_retriever is not None,   # <<< RAG >>>
    }
    return HealthResponse(
        status="healthy" if all(checks.values()) else "starting",
        environment=settings.app_env,
        version=app.version,
        checks=checks,
    )


@app.get("/ready", response_model=HealthResponse)
async def readiness():
    response = await health()
    if response.status != "healthy":
        raise HTTPException(status_code=503, detail="Service is still initialising.")
    return response


def _api_key_matches(provided: Optional[str], expected: str) -> bool:
    """Constant-time API-key comparison; empty/missing key never matches."""
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided.encode(), expected.encode())


def _require_admin_key(x_api_key: Optional[str]) -> None:
    """Enforce ADMIN_API_KEY on operational endpoints when configured."""
    expected = get_settings().admin_api_key
    if expected and not _api_key_matches(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/metrics", response_model=MetricResponse)
async def get_metrics(x_api_key: Optional[str] = Header(default=None)):
    _require_admin_key(x_api_key)
    if metrics is None:
        raise HTTPException(status_code=503, detail="Metrics collector not initialised.")
    summary = metrics.summary
    total = summary["requests_total"]
    errors = summary["errors_total"]
    error_rate = (errors / total * 100) if total else 0
    return MetricResponse(
        total_requests=total,
        total_errors=errors,
        error_rate=f"{error_rate:.2f}%",
        avg_latency_ms=summary["avg_latency_ms"],
        cache_hit_rate=f"{summary['cache_hit_rate']:.2f}%",
        total_input_tokens=summary["input_tokens"],
        total_output_tokens=summary["output_tokens"],
        rag_retrievals=summary["rag_retrievals"],               # <<< RAG >>>
        rag_avg_chunks_used=summary["rag_avg_chunks_used"],     # <<< RAG >>>
    )


@app.get("/cache/stats")
async def cache_stats(x_api_key: Optional[str] = Header(default=None)):
    _require_admin_key(x_api_key)
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache not initialised.")
    return cache.stats


# ── /chat — core endpoint ──────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint.

    Flow:
      1. Security check  (injection filter + PII mask)
      2. Cache lookup
      3. RAG retrieval   (LanceDB hybrid search)       <<< NEW >>>
      4. Prompt augmentation with retrieved context    <<< NEW >>>
      5. LangGraph agent invoke
      6. Output validation
      7. Cache store
      8. Return ChatResponse with rag_sources          <<< NEW >>>
    """
    with RequestTimer() as timer:
        security_notes: list[str] = []

        # ── Step 1: Security ──────────────────────────────────────────────────
        is_allowed, cleaned_message, notes = security.check_input(body.message)
        security_notes.extend(notes)

        if not is_allowed:
            logger.warning("Request blocked by security", extra={"extra_data": {
                "reason": notes,
                "thread_id": body.thread_id,
            }})
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=400,
                detail="Your message was blocked by our security filters.",
            )

        # ── Step 2: Cache lookup ──────────────────────────────────────────────
        # Cache key uses the cleaned (pre-RAG) message so that identical queries
        # hit cache even if the retrieval set would differ by timing.
        cached_response = cache.get(cleaned_message, thread_id=body.thread_id)
        if cached_response is not None:
            metrics.record_request(latency_ms=0, cache_hit=True)
            logger.info("Cache hit", extra={"extra_data": {"thread_id": body.thread_id}})
            return ChatResponse(
                response=cached_response,
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                processing_time_ms=0,
                rag_sources=[],     # cached responses don't surface sources
            )

        # ── Step 3 + 4: RAG retrieval + prompt augmentation ──────────────────
        # <<< RAG >>> — isolated in a try/except; any failure degrades gracefully
        augmented_message = cleaned_message
        rag_sources: list[RAGSource] = []

        settings = get_settings()
        if rag_retriever is not None and settings.rag_enabled:
            try:
                # Sync LanceDB + httpx work — keep it off the event loop
                retrieved = await asyncio.to_thread(
                    rag_retriever.retrieve,
                    query=cleaned_message,
                    doc_id_filter=body.rag_doc_filter,
                )

                augmented_message, used_chunks = rag_context_builder.build_prompt(
                    query=cleaned_message,
                    retrieved_chunks=retrieved,
                )

                # Build RAGSource list for response (text preview only, not full chunk)
                rag_sources = [
                    RAGSource(
                        doc_id=c.doc_id,
                        start_char=c.start_char,
                        end_char=c.end_char,
                        score=round(c.score, 4),
                        dense_rank=c.dense_rank,
                        sparse_rank=c.sparse_rank,
                        text_preview=c.text[:200],
                    )
                    for c in used_chunks
                ]

                metrics.record_rag_retrieval(len(used_chunks))

                logger.info("RAG augmentation complete", extra={"extra_data": {
                    "thread_id":        body.thread_id,
                    "chunks_retrieved": len(retrieved),
                    "chunks_used":      len(used_chunks),
                    "augmented":        augmented_message != cleaned_message,
                }})

            except Exception as exc:
                # RAG failure → fall back to bare query; agent still runs
                logger.warning(
                    "RAG retrieval failed — falling back to bare query",
                    extra={"extra_data": {
                        "thread_id": body.thread_id,
                        "error": str(exc),
                    }},
                )
                metrics.record_rag_fallback()
                augmented_message = cleaned_message

        # ── Step 5: Agent invoke ──────────────────────────────────────────────
        try:
            result = await asyncio.to_thread(
                agent.invoke, augmented_message, thread_id=body.thread_id
            )
        except Exception as exc:
            logger.error(f"Agent invocation failed: {exc}", extra={"extra_data": {
                "thread_id": body.thread_id,
                "error": str(exc),
            }})
            metrics.record_provider_failure()
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=500,
                detail="An error occurred while processing your request.",
            )

        response_text = result["response"]
        model_used    = result["model_used"]

        # ── Step 6: Output validation ─────────────────────────────────────────
        validated_response, output_warnings = security.check_output(response_text)
        security_notes.extend(output_warnings)

        # ── Step 7: Cache store ───────────────────────────────────────────────
        if validated_response != "[Response blocked; potentially harmful content]":
            try:
                cache.set(cleaned_message, validated_response, thread_id=body.thread_id)
            except Exception as exc:
                logger.warning("Cache write failed", extra={"extra_data": {
                    "thread_id": body.thread_id,
                    "error": str(exc),
                }})

    # ── Step 8: Metrics + response ────────────────────────────────────────────
    input_tokens  = int(len(cleaned_message.split()) * 1.3)
    output_tokens = int(len(validated_response.split()) * 1.3)

    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    if security_notes:
        logger.info("Security notes", extra={"extra_data": {
            "notes": security_notes,
            "thread_id": body.thread_id,
        }})

    logger.info("Request completed", extra={"extra_data": {
        "thread_id":    body.thread_id,
        "model_used":   model_used,
        "latency_ms":   round(timer.elapsed_ms, 2),
        "rag_sources":  len(rag_sources),
    }})

    return ChatResponse(
        response=validated_response,
        thread_id=body.thread_id,
        model_used=model_used,
        cached=False,
        processing_time_ms=round(timer.elapsed_ms, 2),
        rag_sources=rag_sources,
    )


# ── /chat/stream — SSE streaming variant of /chat ─────────────────────────────

def _sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat/stream")
@limiter.limit(get_settings().rate_limit)
async def chat_stream(request: Request, body: ChatRequest):
    """
    SSE variant of /chat. Event protocol:

      sources → {"rag_sources": [...]}            (always first)
      token   → {"t": "<delta>"}                  (zero or more)
      done    → full ChatResponse payload; its `response` field is the
                security-validated text — clients MUST replace the streamed
                text with it (PII masking / harmful-content blocking applies
                only to the final text, not individual tokens)
      error   → {"message": "..."}                (terminal)
    """
    # Input security runs before streaming starts so blocks map to HTTP 400
    is_allowed, cleaned_message, _notes = security.check_input(body.message)
    if not is_allowed:
        logger.warning("Request blocked by security", extra={"extra_data": {
            "thread_id": body.thread_id,
        }})
        metrics.record_request(latency_ms=0, error=True)
        raise HTTPException(
            status_code=400,
            detail="Your message was blocked by our security filters.",
        )

    async def event_stream():
        timer = RequestTimer()
        with timer:
            # ── Cache hit → replay as one token + done ────────────────────────
            cached_response = cache.get(cleaned_message, thread_id=body.thread_id)
            if cached_response is not None:
                metrics.record_request(latency_ms=0, cache_hit=True)
                yield _sse("sources", {"rag_sources": []})
                yield _sse("token", {"t": cached_response})
                yield _sse("done", {
                    "response": cached_response,
                    "thread_id": body.thread_id,
                    "model_used": "cache",
                    "cached": True,
                    "processing_time_ms": 0,
                    "rag_sources": [],
                })
                return

            # ── RAG retrieval + augmentation (graceful fallback) ──────────────
            augmented_message = cleaned_message
            rag_sources: list[dict] = []
            settings = get_settings()
            if rag_retriever is not None and settings.rag_enabled:
                try:
                    retrieved = await asyncio.to_thread(
                        rag_retriever.retrieve,
                        query=cleaned_message,
                        doc_id_filter=body.rag_doc_filter,
                    )
                    augmented_message, used_chunks = rag_context_builder.build_prompt(
                        query=cleaned_message,
                        retrieved_chunks=retrieved,
                    )
                    rag_sources = [
                        RAGSource(
                            doc_id=c.doc_id,
                            start_char=c.start_char,
                            end_char=c.end_char,
                            score=round(c.score, 4),
                            dense_rank=c.dense_rank,
                            sparse_rank=c.sparse_rank,
                            text_preview=c.text[:200],
                        ).model_dump()
                        for c in used_chunks
                    ]
                    metrics.record_rag_retrieval(len(used_chunks))
                except Exception as exc:
                    logger.warning(
                        "RAG retrieval failed — falling back to bare query",
                        extra={"extra_data": {
                            "thread_id": body.thread_id,
                            "error": str(exc),
                        }},
                    )
                    metrics.record_rag_fallback()
                    augmented_message = cleaned_message

            yield _sse("sources", {"rag_sources": rag_sources})

            # ── Stream agent tokens ───────────────────────────────────────────
            final_response = ""
            model_used = "unknown"
            try:
                async for ev in agent.astream(
                    augmented_message, thread_id=body.thread_id
                ):
                    if ev["type"] == "token":
                        yield _sse("token", {"t": ev["text"]})
                    else:  # final
                        final_response = ev["response"]
                        model_used = ev["model_used"]
            except Exception as exc:
                logger.error(f"Agent streaming failed: {exc}", extra={"extra_data": {
                    "thread_id": body.thread_id,
                    "error": str(exc),
                }})
                metrics.record_provider_failure()
                metrics.record_request(latency_ms=0, error=True)
                yield _sse("error", {
                    "message": "An error occurred while processing your request.",
                })
                return

            # ── Output validation on the complete text ────────────────────────
            validated_response, _warnings = security.check_output(final_response)

            if validated_response != "[Response blocked; potentially harmful content]":
                try:
                    cache.set(
                        cleaned_message, validated_response,
                        thread_id=body.thread_id,
                    )
                except Exception as exc:
                    logger.warning("Cache write failed", extra={"extra_data": {
                        "thread_id": body.thread_id,
                        "error": str(exc),
                    }})

        metrics.record_request(
            latency_ms=timer.elapsed_ms,
            input_tokens=int(len(cleaned_message.split()) * 1.3),
            output_tokens=int(len(validated_response.split()) * 1.3),
            cache_hit=False,
        )
        logger.info("Streaming request completed", extra={"extra_data": {
            "thread_id":  body.thread_id,
            "model_used": model_used,
            "latency_ms": round(timer.elapsed_ms, 2),
        }})
        yield _sse("done", {
            "response": validated_response,
            "thread_id": body.thread_id,
            "model_used": model_used,
            "cached": False,
            "processing_time_ms": round(timer.elapsed_ms, 2),
            "rag_sources": rag_sources,
        })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable proxy buffering (nginx)
        },
    )


# ── /ingest — admin endpoint for document ingestion ───────────────────────────
# <<< RAG >>> Requires RAG_INGEST_API_KEY; endpoint is disabled until it is set,
#             so the vector store cannot be poisoned by anonymous callers.

@app.post("/ingest", response_model=IngestResponse, status_code=201)
async def ingest_document(
    body: IngestRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Ingest a document into the RAG vector store.

    Embedding + indexing run in a worker thread; the endpoint returns 201
    once the document is fully indexed.

    Note: for large bulk ingestion (>1 000 documents) use IngestionPipeline
    directly from a script rather than this endpoint.
    """
    settings = get_settings()
    if not settings.rag_ingest_api_key:
        raise HTTPException(
            status_code=503,
            detail="Ingestion disabled: RAG_INGEST_API_KEY is not configured.",
        )
    if not _api_key_matches(x_api_key, settings.rag_ingest_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    if rag_retriever is None:
        raise HTTPException(
            status_code=503,
            detail="RAG is not enabled or failed to initialise.",
        )

    embedder = LateChunkingEmbedder(
        ollama_base_url=settings.rag_ollama_url,
        model_name=settings.rag_embed_model,
    )
    pipeline = DocumentIngestionPipeline(
        retriever=rag_retriever,
        embedder=embedder,
    )

    # LanceDB and httpx are sync — keep them off the event loop
    result = await asyncio.to_thread(
        pipeline.ingest_text,
        text=body.text,
        doc_id=body.doc_id,
        metadata=body.metadata,
    )

    logger.info("Ingest via API complete", extra={"extra_data": {
        "doc_id":         result.doc_id,
        "chunks_indexed": result.chunks_indexed,
        "elapsed":        result.elapsed_seconds,
    }})

    return IngestResponse(
        doc_id=result.doc_id,
        chunks_indexed=result.chunks_indexed,
        elapsed_seconds=result.elapsed_seconds,
        success=result.success,
        errors=result.errors,
    )