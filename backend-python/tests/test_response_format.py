"""Tests for response format validation (production)."""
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


class TestResponseFormatProduction:
    def test_chat_response_has_all_required_fields(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        response = client.post("/chat", json={"message": "Test", "thread_id": "test"})
        body = response.json()
        required_fields = ["response", "thread_id", "model_used", "cached", "processing_time_ms"]
        for field in required_fields:
            assert field in body
            assert body[field] is not None

    def test_metrics_response_format(self, monkeypatch):
        metrics = MetricsCollector()
        metrics.record_request(latency_ms=100, input_tokens=10, output_tokens=20)
        install_components(monkeypatch, metrics=metrics)
        client = TestClient(main_module.app)
        response = client.get("/metrics")
        body = response.json()
        assert isinstance(body["total_requests"], int)
        assert isinstance(body["total_errors"], int)
        assert "%" in body["error_rate"]
        assert isinstance(body["avg_latency_ms"], (int, float))
        assert "%" in body["cache_hit_rate"]
        assert isinstance(body["total_input_tokens"], int)
        assert isinstance(body["total_output_tokens"], int)

    def test_health_response_format(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        response = client.get("/health")
        body = response.json()
        assert body["status"] in ["healthy", "starting"]
        assert "environment" in body
        assert "version" in body
        assert isinstance(body["checks"], dict)
        assert set(body["checks"].keys()) == {"security", "cache", "metrics", "agent"}
