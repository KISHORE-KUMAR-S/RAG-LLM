from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.models import MetricResponse
from app.state import require_admin_key
import app.state

router = APIRouter()


@router.get("/metrics", response_model=MetricResponse)
async def get_metrics(x_api_key: Optional[str] = Header(default=None)):
    require_admin_key(x_api_key)
    metrics = app.state.metrics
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
        rag_retrievals=summary["rag_retrievals"],
        rag_avg_chunks_used=summary["rag_avg_chunks_used"],
    )


@router.get("/cache/stats")
async def cache_stats(x_api_key: Optional[str] = Header(default=None)):
    require_admin_key(x_api_key)
    cache = app.state.cache
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache not initialised.")
    return cache.stats
