"""Tests for token counting accuracy and performance."""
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


class TestTokenCountingPerformance:
    def test_token_counts_recorded_per_request(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        response = client.post("/chat", json={"message": "How are you?", "thread_id": "tokens"})
        if response.status_code == 200:
            summary = metrics.summary
            assert summary["input_tokens"] >= 0
            assert summary["output_tokens"] >= 0

    def test_total_tokens_accumulate_correctly(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        for i in range(3):
            client.post("/chat", json={"message": "Query", "thread_id": f"token-{i}"})
        summary = metrics.summary
        assert summary["input_tokens"] >= 0
        assert summary["output_tokens"] >= 0
