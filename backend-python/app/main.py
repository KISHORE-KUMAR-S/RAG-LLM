"""
Production LangGraph API — main FastAPI application.
"""
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from dotenv import load_dotenv

from app.config import get_settings
from app.models import ErrorResponse
from app.lifespan import lifespan
import app.state as app_state
from app.routes import health as health_router
from app.routes import admin as admin_router
from app.routes import chat as chat_router
from app.routes import stream as stream_router
from app.routes import ingest as ingest_router

load_dotenv()

app = FastAPI(
    title="Production LangGraph API",
    description="Production-ready chat API with RAG (LanceDB + nomic-embed-text), "
                "security, caching, and observability.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = app_state.limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    metrics = app_state.metrics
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
    metrics = app_state.metrics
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
    metrics = app_state.metrics
    if metrics:
        metrics.record_request(latency_ms=0, error=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_server_error",
            message="An internal server error occurred.",
        ).model_dump(),
    )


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
            "ingest":      "/ingest",
        },
    }


app.include_router(health_router.router)
app.include_router(admin_router.router)
app.include_router(chat_router.router)
app.include_router(stream_router.router)
app.include_router(ingest_router.router)


# Backward compat: allow import app.main as m; m.security
def __getattr__(name):
    if name in ('security', 'cache', 'metrics', 'agent', 'rag_retriever', 'rag_context_builder', 'logger'):
        return getattr(app_state, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
