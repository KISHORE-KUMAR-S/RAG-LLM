"""
Centralized Configuration
Uses pydantic-settings for validated environment variables.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):

    # LLM Configuration
    openai_api_key: str
    primary_model: str = "llama3.2"
    fallback_model: str = "llama3.2"

    # LangSmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str
    langchain_project: str = "production-rag-llm-api"

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: int = 300
    max_retries: int = 3

    # RAG — LanceDB + nomic-embed-text
    rag_enabled: bool = True
    rag_db_path: str = "./lancedb_data"
    rag_embed_model: str = "nomic-embed-text"
    rag_ollama_url: str = "http://localhost:11434"
    rag_top_k: int = 6
    rag_dense_weight: float = 0.7       # 0.0 = sparse-only, 1.0 = dense-only
    rag_max_context_chars: int = 3_500  # budget injected into the LLM prompt
    # Threshold compares against RRF scores, which max out at
    # ~1/(rrf_k+1) ≈ 0.016 with rrf_k=60 — keep this well below that.
    rag_min_score_threshold: float = 0.0
    rag_use_token_embeddings: bool = False  # True requires transformers + torch
    rag_ingest_api_key: str = ""  # required for /ingest; endpoint is disabled while unset
    admin_api_key: str = ""  # if set, /metrics and /cache/stats require X-API-Key header

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"
    
@lru_cache
def get_settings() -> Settings:
    """Cached settings instance - loaded once, reused everywhere."""
    return Settings()