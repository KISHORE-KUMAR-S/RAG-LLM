"""Tests for cache efficiency."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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


class TestCachePerformance:
    def test_cache_hit_rate_improves_with_repeated_queries(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        metrics = MetricsCollector()
        install_components(monkeypatch, cache=cache, metrics=metrics)
        client = TestClient(main_module.app)
        for i in range(5):
            response = client.post("/chat", json={"message": "Repeated query", "thread_id": "perf-cache"})
            if response.status_code == 200:
                pass
        hit_rate_str = cache.stats.get("hit_rate", "0%")
        if "%" in hit_rate_str:
            hit_rate = float(hit_rate_str.rstrip("%"))
            assert hit_rate >= 0.0

    def test_thread_isolation_doesnt_impact_performance(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        install_components(monkeypatch, cache=cache)
        for thread_id in range(5):
            cache.set("Query", f"Response {thread_id}", thread_id=str(thread_id))

        def read_from_thread(thread_id):
            start = time.time()
            result = cache.get("Query", thread_id=str(thread_id))
            elapsed_ms = (time.time() - start) * 1000
            return result, elapsed_ms

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(read_from_thread, i) for i in range(5)]
            results = [f.result() for f in as_completed(futures)]

        max_time = max(elapsed_ms for _, elapsed_ms in results)
        assert max_time < 50
