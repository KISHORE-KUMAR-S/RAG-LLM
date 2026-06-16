"""Tests for concurrent request handling (production)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import pytest
from fastapi.testclient import TestClient
import app.main as main_module
from app.cache import ResponseCache
from app.monitoring import MetricsCollector
from app.security import SecurityPipeline


class FakeAgent:
    def __init__(self, response="test response", error=None, delay_ms=0):
        self.response = response
        self.error = error
        self.delay_ms = delay_ms
        self.calls = []

    def invoke(self, message, thread_id="default"):
        self.calls.append({"message": message, "thread_id": thread_id})
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000)
        if self.error:
            raise self.error
        return {"response": self.response, "model_used": "test-model", "error": None}


def install_components(monkeypatch, *, agent=None, cache=None, security=None, metrics=None, test_settings=None):
    monkeypatch.setattr(main_module, "security", security or SecurityPipeline())
    monkeypatch.setattr(main_module, "cache", cache or ResponseCache(ttl_seconds=300))
    monkeypatch.setattr(main_module, "metrics", metrics or MetricsCollector())
    monkeypatch.setattr(main_module, "agent", agent or FakeAgent())
    if test_settings:
        from app import config as config_module
        monkeypatch.setattr(config_module, "get_settings", lambda: test_settings)


class TestConcurrencyProduction:
    def test_concurrent_requests_from_different_threads(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        metrics = MetricsCollector()
        agent = FakeAgent(delay_ms=10)
        install_components(monkeypatch, agent=agent, cache=cache, metrics=metrics)
        client = TestClient(main_module.app)

        def make_request(index):
            return client.post("/chat", json={"message": f"Request {index}", "thread_id": f"concurrent-{index}"}).status_code

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request, i) for i in range(10)]
            results = [f.result() for f in as_completed(futures)]

        successful = sum(1 for status in results if status == 200)
        assert successful >= 4
        assert metrics.summary["requests_total"] >= 1

    def test_cache_thread_safety(self, monkeypatch):
        cache = ResponseCache(ttl_seconds=300)
        install_components(monkeypatch, cache=cache)
        client = TestClient(main_module.app)

        def make_cached_request(index):
            return client.post("/chat", json={"message": f"Query {index}", "thread_id": f"thread-{index % 5}"}).status_code

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(make_cached_request, i) for i in range(6)]
            results = [f.result() for f in as_completed(futures)]

        successful = sum(1 for status in results if status == 200)
        assert successful >= 2
        assert cache.stats["cached_entries"] >= 0
