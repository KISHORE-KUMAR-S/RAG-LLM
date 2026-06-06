from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from langsmith import traceable
from dotenv import load_dotenv

from app.config import get_settings
from app.models import ChatRequest, ChatResponse, HealthResponse, MetricResponse, ErrorResponse

from app.security import SecurityPipeline
from app.cache import ResponseCache
from app.monitoring import get_logger, MetricsCollector, RequestTimer
from app.agent import ProductionAgent

load_dotenv()

security: SecurityPipeline = None
cache: ResponseCache = None
metrics: MetricsCollector = None
agent: ProductionAgent = None
logger = get_logger()

# Lifespan (startup/shutdown)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all components on startup, cleanup on shutdown. This is the modern FastAPI pattern (replaces @app.on_event).
    """

    global security, cache, metrics, agent

    settings = get_settings()

    logger.info("Starting poduction API...", extra = {"extra_data": {
        "environment": settings.app_env,
        "primary_model": settings.primary_model,
        "tracing_enabled": settings.langchain_tracing_v2,
    }})

    # Initialize components
    security = SecurityPipeline()
    cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    metrics = MetricsCollector()
    agent = ProductionAgent()

    logger.info("All components initialized. Ready to serve requests.")

    yield # App is running

    # Shutdown
    logger.info("Shutting down...", extra={"extra_data": metrics.summary})


# Rate Limiter Setup
limiter = Limiter(key_func=get_remote_address)

# FastAPI app
app = FastAPI(
    title="Production LangGraph API",
    description="A production-ready chat API with security, caching and observability.",
    version="1.0.0",
    lifespan=lifespan
)

app.state.limiter = limiter

# Exception Handlers
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.warning(
        "Rate limit exceeded",
        extra={
            "extra_data": {
                "client_ip": get_remote_address(request),
                "path": request.url.path,
            }
        },
    )

    if metrics:
        metrics.increment("rate_limit_exceeded")

    return JSONResponse(
        status_code=429,
        content=ErrorResponse(
            error="rate_limit_exceeded",
            message="Too many requests. Please try again later."
        ).model_dump()
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(
        "HTTP exception",
        extra={
            "extra_data": {
                "path": request.url.path,
                "status_code": exc.status_code,
                "detail": exc.detail,
            }
        },
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="http_error",
            message=str(exc.detail),
            detail=str(exc.detail),
        ).model_dump()
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(
        "Request validation failed",
        extra={
            "extra_data": {
                "path": request.url.path,
                "errors": exc.errors(),
            }
        },
    )

    if metrics:
        metrics.record_request(latency_ms=0, error=True)

    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="validation_error",
            message="Request validation failed.",
            detail=str(exc.errors()),
        ).model_dump()
    )

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(
        "Unhandled exception",
        extra={
            "extra_data": {
                "path": request.url.path,
                "error": str(exc),
            }
        },
    )

    if metrics:
        metrics.record_request(latency_ms=0, error=True)

    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_server_error",
            message="An internal server error occurred.",
        ).model_dump()
    )

# === ENDPOINTS ===
@app.get("/")
async def root():
    """Basic API index."""
    return {
        "name": app.title,
        "version": app.version,
        "endpoints": {
            "chat": "/chat",
            "health": "/health",
            "readiness": "/ready",
            "metrics": "/metrics",
            "cache_stats": "/cache/stats",
        },
    }

@app.get("/health", response_model=HealthResponse)
async def health():
    """Return service health and component status."""
    settings = get_settings()
    checks = {
        "security": security is not None,
        "cache": cache is not None,
        "metrics": metrics is not None,
        "agent": agent is not None,
    }

    return HealthResponse(
        status="healthy" if all(checks.values()) else "starting",
        environment=settings.app_env,
        version=app.version,
        checks=checks,
    )

@app.get("/ready", response_model=HealthResponse)
async def readiness():
    """Return 200 only when all runtime components are initialized."""
    response = await health()
    if response.status != "healthy":
        raise HTTPException(
            status_code=503,
            detail="Service is still initializing."
        )
    return response

@app.get("/metrics", response_model=MetricResponse)
async def get_metrics():
    """Return aggregate request and token metrics."""
    if metrics is None:
        raise HTTPException(
            status_code=503,
            detail="Metrics collector is not initialized."
        )

    summary = metrics.summary
    total_requests = summary["requests_total"]
    total_errors = summary["errors_total"]
    error_rate = (
        (total_errors / total_requests) * 100
        if total_requests
        else 0
    )

    return MetricResponse(
        total_requests=total_requests,
        total_errors=total_errors,
        error_rate=f"{error_rate:.2f}%",
        avg_latency_ms=summary["avg_latency_ms"],
        cache_hit_rate=f"{summary['cache_hit_rate']:.2f}%",
        total_input_tokens=summary["input_tokens"],
        total_output_tokens=summary["output_tokens"],
    )

@app.get("/cache/stats")
async def cache_stats():
    """Return cache hit/miss and entry statistics."""
    if cache is None:
        raise HTTPException(
            status_code=503,
            detail="Cache is not initialized."
        )

    return cache.stats

@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint.

    Flow:
    1. Security check (injection + PII masking)
    2. Cache lookup
    3. LangGraph agent invoke (if cache miss)
    4. Output Validation
    5. Cache store
    6. Return response
    """

    with RequestTimer() as timer:
        security_notes = []

        # Step 1: Security Check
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
                detail="Your message was blocked by our security filters."
            )
        
        # Step 2: Cache Lookup
        cached_response = cache.get(cleaned_message, thread_id=body.thread_id)
        if cached_response is not None:
            metrics.record_request(latency_ms=0, cache_hit=True)
            logger.info("Cache hit", extra={"extra_data": {
                "thread_id": body.thread_id
            }})

            return ChatResponse(
                response=cached_response,
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                processing_time_ms=0,
            )
        
        # Step 3: Invoke LangGraph Agent
        try:
            result = agent.invoke(cleaned_message, thread_id=body.thread_id)
        except Exception as e:
            logger.error(f"Agent invocation failed: {e}", extra={"extra_data": {
                "thread_id": body.thread_id,
                "error": str(e)
            }})
            metrics.record_provider_failure()
            metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=500,
                detail="An error occurred while processing your request."
            )

        response_text = result["response"]
        model_used = result["model_used"]

        # Step 4: Output Validation
        validated_response, output_warnings = security.check_output(response_text)
        security_notes.extend(output_warnings)

        # Step 5: Cache Store
        if validated_response != "[Response blocked; potentially harmful content]":
            try:
                cache.set(cleaned_message, validated_response, thread_id=body.thread_id)
            except Exception as e:
                logger.warning("Cache write failed", extra={"extra_data": {
                    "thread_id": body.thread_id,
                    "error": str(e),
                }})

    # Step 6: Log & Record Metrics
    input_tokens = int(len(cleaned_message.split()) * 1.3)
    output_tokens = int(len(validated_response.split()) * 1.3)

    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    if security_notes:
        logger.info("Security Notes", extra={"extra_data": {
            "notes": security_notes,
            "thread_id": body.thread_id,
        }})

    logger.info("Request completed", extra={"extra_data": {
        "thread_id": body.thread_id,
        "model_used": model_used,
        "latency_ms": round(timer.elapsed_ms, 2),
    }})

    return ChatResponse(
        response=validated_response,
        thread_id=body.thread_id,
        model_used=model_used,
        cached=False,
        processing_time_ms=round(timer.elapsed_ms, 2)
    )
