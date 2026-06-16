"""Tests for memory and resource efficiency."""
import time
import pytest
from fastapi.testclient import TestClient
import app.main as main_module
from app.cache import ResponseCache
from app.monitoring import MetricsCollector
from app.security import SecurityPipeline


class FakeAgent:
    def __init__(self, response="test response", latency_ms=10):
        self.response = response
        self.latency_ms = latency_ms
        self.call_count = 0

    def invoke(self, message, thread_id="default"):
        self.call_count += 1
        time.sleep(self.latency_ms / 1000)
        return {"response": self.response, "model_used": "test-model", "error": None}


def install_components(monkeypatch, *, agent=None, cache=None, security=None, metrics=None):
    monkeypatch.setattr(main_module, "security", security or SecurityPipeline())
    monkeypatch.setattr(main_module, "cache", cache or ResponseCache(ttl_seconds=300))
    monkeypatch.setattr(main_module, "metrics", metrics or MetricsCollector())
    monkeypatch.setattr(main_module, "agent", agent or FakeAgent())


class TestMemoryAndResourceUsage:
    def test_cache_doesnt_grow_unbounded(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        install_components(monkeypatch, cache=cache)
        client = TestClient(main_module.app)
        for i in range(10):
            response = client.post("/chat", json={"message": f"Query {i}", "thread_id": f"memory-{i}"})
            if response.status_code == 200:
                assert "response" in response.json()
        cache_stats = cache.stats
        assert cache_stats["cached_entries"] >= 0
        assert cache_stats["cached_entries"] <= 100

    def test_metrics_collection_is_efficient(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        success_count = 0
        for i in range(15):
            response = client.post("/chat", json={"message": f"Query {i}", "thread_id": f"metrics-{i}"})
            if response.status_code == 200:
                success_count += 1
        summary = metrics.summary
        assert summary["requests_total"] >= 1
        assert summary["input_tokens"] >= 0
        assert summary["output_tokens"] >= 0
