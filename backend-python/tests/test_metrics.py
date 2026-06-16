"""Tests for /metrics endpoint (production)."""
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
            import time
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


class TestMetricsEndpointProduction:
    def test_metrics_aggregates_requests_correctly(self, monkeypatch):
        metrics = MetricsCollector()
        metrics.record_request(latency_ms=100, input_tokens=10, output_tokens=20)
        metrics.record_request(latency_ms=200, input_tokens=15, output_tokens=25)
        metrics.record_request(latency_ms=50, input_tokens=5, output_tokens=10, error=True)
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        response = client.get("/metrics")
        assert response.status_code == 200
        body = response.json()
        assert body["total_requests"] == 3
        assert body["total_errors"] == 1
        assert float(body["error_rate"].rstrip("%")) == pytest.approx(33.33, abs=0.1)
        assert body["avg_latency_ms"] == pytest.approx(116.67, abs=0.1)
        assert body["total_input_tokens"] == 30
        assert body["total_output_tokens"] == 55

    def test_metrics_cache_hit_rate(self, monkeypatch):
        metrics = MetricsCollector()
        metrics.record_request(latency_ms=100, cache_hit=True)
        metrics.record_request(latency_ms=100, cache_hit=True)
        metrics.record_request(latency_ms=100, cache_hit=False)
        metrics.record_request(latency_ms=100, cache_hit=False)
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        response = client.get("/metrics")
        assert float(response.json()["cache_hit_rate"].rstrip("%")) == 50.0

    def test_metrics_zero_division_safety(self, monkeypatch):
        metrics = MetricsCollector()
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        response = client.get("/metrics")
        body = response.json()
        assert body["total_requests"] == 0
        assert body["error_rate"] == "0.00%"
        assert body["cache_hit_rate"] == "0.00%"

    def test_metrics_uninitialized_returns_503(self, monkeypatch):
        install_components(monkeypatch, metrics=None)
        main_module.metrics = None
        client = TestClient(main_module.app)
        response = client.get("/metrics")
        assert response.status_code == 503
