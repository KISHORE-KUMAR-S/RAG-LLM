import json
import secrets
from typing import Optional

from fastapi import HTTPException
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import get_settings


security = None
cache = None
metrics = None
agent = None
rag_retriever = None
rag_context_builder = None
logger = None

limiter = Limiter(key_func=get_remote_address)


def api_key_matches(provided: Optional[str], expected: str) -> bool:
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided.encode(), expected.encode())


def require_admin_key(x_api_key: Optional[str]) -> None:
    expected = get_settings().admin_api_key
    if expected and not api_key_matches(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def error_body(status_code: int, message: str, detail: str = "") -> dict:
    from app.models import ErrorResponse
    return ErrorResponse(
        error="http_error" if status_code < 500 else "internal_server_error",
        message=message,
        detail=detail or message,
    ).model_dump()


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
