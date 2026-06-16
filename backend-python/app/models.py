"""
API Requests and Response Models
Pydantic models for input validation and response structure.
"""

from pydantic import BaseModel, Field
from datetime import datetime, timezone
from typing import Optional


class RAGSource(BaseModel):
    """A single retrieved chunk surfaced to the caller for transparency."""
    doc_id: str
    start_char: int
    end_char: int
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    text_preview: str           # first 200 chars of the chunk (not the full text)


class ChatRequest(BaseModel):
    """Incoming chat request."""
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's message to the agent",
    )
    thread_id: str = Field(
        default="default",
        description="Conversation thread ID",
    )
    rag_doc_filter: Optional[str] = Field(
        default=None,
        description="Restrict RAG retrieval to a specific doc_id",
    )


class ChatResponse(BaseModel):
    """Chat response returned to the client."""
    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    rag_sources: list[RAGSource] = Field(
        default_factory=list,
        description="Retrieved context chunks used to augment the query",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    environment: str
    version: str = "1.0.0"
    checks: dict = Field(default_factory=dict)


class MetricResponse(BaseModel):
    """Metrics endpoint response."""
    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int
    rag_retrievals: int = 0
    rag_avg_chunks_used: float = 0.0


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    message: str | None = None
    detail: str | None = None
    request_id: str | None = None


class IngestRequest(BaseModel):
    """Request body for the document ingestion admin endpoint."""
    text: str = Field(..., min_length=1, description="Raw document text to ingest")
    doc_id: Optional[str] = Field(
        default=None,
        description="Stable document identifier. Auto-generated if omitted.",
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Arbitrary key-value pairs stored with every chunk",
    )


class IngestResponse(BaseModel):
    """Response from the document ingestion endpoint."""
    doc_id: str
    chunks_indexed: int
    elapsed_seconds: float
    success: bool
    errors: list[str] = Field(default_factory=list)