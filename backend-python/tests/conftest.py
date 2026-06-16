import os
from types import SimpleNamespace

import pytest


os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("LANGCHAIN_API_KEY", "test-langchain-key")


@pytest.fixture
def test_settings():
    return SimpleNamespace(
        app_env="test",
        primary_model="primary-test-model",
        fallback_model="fallback-test-model",
        langchain_tracing_v2=False,
        cache_ttl_seconds=300,
        max_retries=2,
        rate_limit="10000/minute",  # Disable rate limiting for tests
    )

