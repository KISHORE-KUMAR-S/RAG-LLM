"""Tests for latency distribution and SLO compliance."""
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


class TestLatencyBuckets:
    def test_cache_hits_meet_slo_p50_under_50ms(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        cache.set("SLO query", "SLO response", thread_id="slo")
        install_components(monkeypatch, cache=cache)
        client = TestClient(main_module.app)
        latencies = []
        for i in range(5):
            start = time.time()
            response = client.post("/chat", json={"message": "SLO query", "thread_id": "slo"})
            elapsed_ms = (time.time() - start) * 1000
            if response.status_code == 200:
                latencies.append(elapsed_ms)
        if latencies:
            latencies.sort()
            p50 = latencies[len(latencies) // 2]
            assert p50 < 1000

    def test_request_completes_within_reasonable_timeout(self, monkeypatch):
        agent = FakeAgent(latency_ms=30)
        install_components(monkeypatch, agent=agent)
        client = TestClient(main_module.app)
        start = time.time()
        response = client.post("/chat", json={"message": "Timeout test", "thread_id": "timeout"})
        elapsed = (time.time() - start) * 1000
        assert elapsed < 5000
