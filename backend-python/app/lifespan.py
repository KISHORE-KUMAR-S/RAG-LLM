from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.monitoring import get_logger
from app.security import SecurityPipeline
from app.cache import ResponseCache
from app.monitoring import MetricsCollector
from app.agent import ProductionAgent
from app.rag.retriever import LanceRetriever as HybridRetriever
from app.rag.embedder import LateChunkingEmbedder
from app.rag.context_builder import ContextBuilder
import app.state


logger = get_logger()
app.state.logger = logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    logger.info("Starting production API...", extra={"extra_data": {
        "environment": settings.app_env,
        "primary_model": settings.primary_model,
        "rag_enabled": settings.rag_enabled,
        "rag_embed_model": settings.rag_embed_model,
        "rag_db_path": settings.rag_db_path,
    }})

    app.state.security = SecurityPipeline()
    app.state.cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    app.state.metrics = MetricsCollector()
    app.state.agent = ProductionAgent()

    if settings.rag_enabled:
        try:
            embedder = LateChunkingEmbedder(
                ollama_base_url=settings.rag_ollama_url,
                model_name=settings.rag_embed_model,
            )
            app.state.rag_retriever = HybridRetriever(
                db_path=settings.rag_db_path,
                embedder=embedder,
                top_k=settings.rag_top_k,
                dense_weight=settings.rag_dense_weight,
            )
            app.state.rag_retriever.connect()

            app.state.rag_context_builder = ContextBuilder(
                max_context_chars=settings.rag_max_context_chars,
                min_score_threshold=settings.rag_min_score_threshold,
            )
            logger.info(
                "RAG initialised: %d chunks in store",
                app.state.rag_retriever.count(),
            )
        except Exception as exc:
            logger.error(
                "RAG init failed — running without RAG: %s", exc,
                extra={"extra_data": {"error": str(exc)}},
            )
            app.state.rag_retriever = None
            app.state.rag_context_builder = None

    logger.info("All components initialised. Ready to serve requests.")

    yield

    logger.info("Shutting down...", extra={"extra_data": app.state.metrics.summary})
    if app.state.rag_retriever is not None:
        app.state.rag_retriever.close()
