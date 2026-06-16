from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.models import HealthResponse
import app.state

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    settings = get_settings()
    s = app.state
    checks = {
        "security":      s.security is not None,
        "cache":         s.cache is not None,
        "metrics":       s.metrics is not None,
        "agent":         s.agent is not None,
        "rag_retriever": s.rag_retriever is not None,
    }
    return HealthResponse(
        status="healthy" if all(checks.values()) else "starting",
        environment=settings.app_env,
        checks=checks,
    )


@router.get("/ready", response_model=HealthResponse)
async def readiness():
    response = await health()
    if response.status != "healthy":
        raise HTTPException(status_code=503, detail="Service is still initialising.")
    return response
