"""Tests for response time performance."""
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


class TestResponseTimePerformance:
    def test_cache_hit_is_fast(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        cache.set("Cached query", "Cached response", thread_id="test")
        install_components(monkeypatch, cache=cache)
        client = TestClient(main_module.app)
        start = time.time()
        response = client.post("/chat", json={"message": "Cached query", "thread_id": "test"})
        elapsed_ms = (time.time() - start) * 1000
        assert response.status_code == 200
        assert response.json()["cached"] is True
        assert elapsed_ms < 100

    def test_request_processing_time_recorded_accurately(self, monkeypatch):
        agent = FakeAgent(latency_ms=50)
        install_components(monkeypatch, agent=agent)
        client = TestClient(main_module.app)
        response = client.post("/chat", json={"message": "Test query", "thread_id": "test"})
        assert response.json()["processing_time_ms"] >= 40

    def test_average_latency_calculated_correctly(self, monkeypatch):
        metrics = MetricsCollector()
        metrics.record_request(latency_ms=100)
        metrics.record_request(latency_ms=200)
        metrics.record_request(latency_ms=300)
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        assert client.get("/metrics").json()["avg_latency_ms"] == 200.0
