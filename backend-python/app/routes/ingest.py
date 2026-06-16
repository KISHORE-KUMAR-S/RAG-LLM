import asyncio
from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.config import get_settings
from app.models import IngestRequest, IngestResponse
from app.rag.embedder import LateChunkingEmbedder
from app.rag.ingestion import DocumentIngestionPipeline
from app.state import api_key_matches
import app.state

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, status_code=201)
async def ingest_document(
    body: IngestRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    settings = get_settings()
    if not settings.rag_ingest_api_key:
        raise HTTPException(
            status_code=503,
            detail="Ingestion disabled: RAG_INGEST_API_KEY is not configured.",
        )
    if not api_key_matches(x_api_key, settings.rag_ingest_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    s = app.state
    if s.rag_retriever is None:
        raise HTTPException(
            status_code=503,
            detail="RAG is not enabled or failed to initialise.",
        )

    embedder = LateChunkingEmbedder(
        ollama_base_url=settings.rag_ollama_url,
        model_name=settings.rag_embed_model,
    )
    pipeline = DocumentIngestionPipeline(
        retriever=s.rag_retriever,
        embedder=embedder,
    )

    result = await asyncio.to_thread(
        pipeline.ingest_text,
        text=body.text,
        doc_id=body.doc_id,
        metadata=body.metadata,
    )

    s.logger.info("Ingest via API complete", extra={"extra_data": {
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
