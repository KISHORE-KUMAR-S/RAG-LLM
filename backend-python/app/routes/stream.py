import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.models import ChatRequest, RAGSource
from app.monitoring import RequestTimer
from app.state import limiter, estimate_tokens, sse
import app.state

router = APIRouter()


@router.post("/chat/stream")
@limiter.limit(get_settings().rate_limit)
async def chat_stream(request: Request, body: ChatRequest):
    s = app.state
    is_allowed, cleaned_message, _notes = s.security.check_input(body.message)
    if not is_allowed:
        s.logger.warning("Request blocked by security", extra={"extra_data": {
            "thread_id": body.thread_id,
        }})
        s.metrics.record_request(latency_ms=0, error=True)
        raise HTTPException(
            status_code=400,
            detail="Your message was blocked by our security filters.",
        )

    async def event_stream():
        timer = RequestTimer()
        with timer:
            cached_response = s.cache.get(cleaned_message, thread_id=body.thread_id)
            if cached_response is not None:
                s.metrics.record_request(latency_ms=0, cache_hit=True)
                yield sse("sources", {"rag_sources": []})
                yield sse("token", {"t": cached_response})
                yield sse("done", {
                    "response": cached_response,
                    "thread_id": body.thread_id,
                    "model_used": "cache",
                    "cached": True,
                    "processing_time_ms": 0,
                    "rag_sources": [],
                })
                return

            augmented_message = cleaned_message
            rag_sources: list[dict] = []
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
                        ).model_dump()
                        for c in used_chunks
                    ]
                    s.metrics.record_rag_retrieval(len(used_chunks))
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

            yield sse("sources", {"rag_sources": rag_sources})

            final_response = ""
            model_used = "unknown"
            try:
                async for ev in s.agent.astream(
                    augmented_message, thread_id=body.thread_id
                ):
                    if ev["type"] == "token":
                        yield sse("token", {"t": ev["text"]})
                    else:
                        final_response = ev["response"]
                        model_used = ev["model_used"]
            except Exception as exc:
                s.logger.error(f"Agent streaming failed: {exc}", extra={"extra_data": {
                    "thread_id": body.thread_id,
                    "error": str(exc),
                }})
                s.metrics.record_provider_failure()
                s.metrics.record_request(latency_ms=0, error=True)
                yield sse("error", {
                    "message": "An error occurred while processing your request.",
                })
                return

            validated_response, _warnings = s.security.check_output(final_response)

            if validated_response != "[Response blocked; potentially harmful content]":
                try:
                    s.cache.set(
                        cleaned_message, validated_response,
                        thread_id=body.thread_id,
                    )
                except Exception as exc:
                    s.logger.warning("Cache write failed", extra={"extra_data": {
                        "thread_id": body.thread_id,
                        "error": str(exc),
                    }})

        s.metrics.record_request(
            latency_ms=timer.elapsed_ms,
            input_tokens=estimate_tokens(cleaned_message),
            output_tokens=estimate_tokens(validated_response),
            cache_hit=False,
        )
        s.logger.info("Streaming request completed", extra={"extra_data": {
            "thread_id":  body.thread_id,
            "model_used": model_used,
            "latency_ms": round(timer.elapsed_ms, 2),
        }})
        yield sse("done", {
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
            "X-Accel-Buffering": "no",
        },
    )
