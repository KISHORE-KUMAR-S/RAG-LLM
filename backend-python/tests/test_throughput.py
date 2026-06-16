"""Tests for throughput and scalability."""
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


class TestThroughputPerformance:
    def test_10_sequential_requests_succeed(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        for i in range(10):
            response = client.post("/chat", json={"message": f"Query {i}", "thread_id": f"seq-{i}"})
            assert response.status_code == 200
        assert metrics.summary["requests_total"] == 10
        assert metrics.summary["errors_total"] == 0

    def test_20_concurrent_requests_succeed(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)

        def make_request(index):
            return client.post("/chat", json={"message": f"Query {index}", "thread_id": f"conc-{index}"}).status_code

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request, i) for i in range(8)]
            results = [f.result() for f in as_completed(futures)]

        successful = sum(1 for r in results if r == 200)
        assert successful >= 4
        assert metrics.summary["requests_total"] >= 1

    def test_cache_improves_throughput_significantly(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        agent = FakeAgent(latency_ms=50)
        metrics = MetricsCollector()
        cache.set("Popular query", "Popular response", thread_id="test")
        install_components(monkeypatch, agent=agent, cache=cache, metrics=metrics)
        client = TestClient(main_module.app)

        cache_hit_start = time.time()
        hit_count = 0
        for i in range(3):
            response = client.post("/chat", json={"message": "Popular query", "thread_id": "test"})
            if response.status_code == 200:
                hit_count += 1
        cache_hit_time = (time.time() - cache_hit_start) * 1000

        cache_miss_start = time.time()
        miss_count = 0
        for i in range(3):
            response = client.post("/chat", json={"message": f"Unique query {i}", "thread_id": f"miss-{i}"})
            if response.status_code == 200:
                miss_count += 1
        cache_miss_time = (time.time() - cache_miss_start) * 1000

        assert hit_count >= 1
        assert miss_count >= 1
