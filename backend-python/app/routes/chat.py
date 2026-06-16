import asyncio

from fastapi import APIRouter, HTTPException, Request
from langsmith import traceable

from app.config import get_settings
from app.models import ChatRequest, ChatResponse, RAGSource
from app.monitoring import RequestTimer
from app.state import limiter, estimate_tokens
import app.state

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint")
async def chat(request: Request, body: ChatRequest):
    with RequestTimer() as timer:
        s = app.state
        security_notes: list[str] = []

        is_allowed, cleaned_message, notes = s.security.check_input(body.message)
        security_notes.extend(notes)

        if not is_allowed:
            s.logger.warning("Request blocked by security", extra={"extra_data": {
                "reason": notes,
                "thread_id": body.thread_id,
            }})
            s.metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=400,
                detail="Your message was blocked by our security filters.",
            )

        cached_response = s.cache.get(cleaned_message, thread_id=body.thread_id)
        if cached_response is not None:
            s.metrics.record_request(latency_ms=0, cache_hit=True)
            s.logger.info("Cache hit", extra={"extra_data": {"thread_id": body.thread_id}})
            return ChatResponse(
                response=cached_response,
                thread_id=body.thread_id,
                model_used="cache",
                cached=True,
                processing_time_ms=0,
                rag_sources=[],
            )

        augmented_message = cleaned_message
        rag_sources: list[RAGSource] = []

        settings = get_settings()
        if s.rag_retriever is not None and settings.rag_enabled:
            try:
                retrieved = await asyncio.to_thread(
                    s.rag_retriever.retrieve,
                    query=cleaned_message,
                    doc_id_filter=body.rag_doc_filter,
                )

                augmented_message, used_chunks = s.rag_context_builder.build_prompt(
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
                    )
                    for c in used_chunks
                ]

                s.metrics.record_rag_retrieval(len(used_chunks))

                s.logger.info("RAG augmentation complete", extra={"extra_data": {
                    "thread_id":        body.thread_id,
                    "chunks_retrieved": len(retrieved),
                    "chunks_used":      len(used_chunks),
                    "augmented":        augmented_message != cleaned_message,
                }})

            except Exception as exc:
                s.logger.warning(
                    "RAG retrieval failed — falling back to bare query",
                    extra={"extra_data": {
                        "thread_id": body.thread_id,
                        "error": str(exc),
                    }},
                )
                s.metrics.record_rag_fallback()
                augmented_message = cleaned_message

        try:
            result = await asyncio.to_thread(
                s.agent.invoke, augmented_message, thread_id=body.thread_id
            )
        except Exception as exc:
            s.logger.error(f"Agent invocation failed: {exc}", extra={"extra_data": {
                "thread_id": body.thread_id,
                "error": str(exc),
            }})
            s.metrics.record_provider_failure()
            s.metrics.record_request(latency_ms=0, error=True)
            raise HTTPException(
                status_code=500,
                detail="An error occurred while processing your request.",
            )

        response_text = result["response"]
        model_used    = result["model_used"]

        validated_response, output_warnings = s.security.check_output(response_text)
        security_notes.extend(output_warnings)

        if validated_response != "[Response blocked; potentially harmful content]":
            try:
                s.cache.set(cleaned_message, validated_response, thread_id=body.thread_id)
            except Exception as exc:
                s.logger.warning("Cache write failed", extra={"extra_data": {
                    "thread_id": body.thread_id,
                    "error": str(exc),
                }})

    input_tokens  = estimate_tokens(cleaned_message)
    output_tokens = estimate_tokens(validated_response)

    s.metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    if security_notes:
        s.logger.info("Security notes", extra={"extra_data": {
            "notes": security_notes,
            "thread_id": body.thread_id,
        }})

    s.logger.info("Request completed", extra={"extra_data": {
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
