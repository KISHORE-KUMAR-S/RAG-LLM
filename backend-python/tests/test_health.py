"""Tests for /health and /ready endpoints (production)."""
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


class TestHealthEndpointProduction:
    def test_health_all_components_initialized(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "healthy"
        assert body["checks"]["security"] is True
        assert body["checks"]["cache"] is True
        assert body["checks"]["metrics"] is True
        assert body["checks"]["agent"] is True

    def test_health_reports_starting_if_components_missing(self, monkeypatch):
        monkeypatch.setattr(main_module, "security", None)
        monkeypatch.setattr(main_module, "cache", None)
        monkeypatch.setattr(main_module, "metrics", None)
        monkeypatch.setattr(main_module, "agent", None)
        client = TestClient(main_module.app)
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "starting"

    def test_readiness_returns_503_if_starting(self, monkeypatch):
        monkeypatch.setattr(main_module, "security", None)
        monkeypatch.setattr(main_module, "cache", None)
        monkeypatch.setattr(main_module, "metrics", None)
        monkeypatch.setattr(main_module, "agent", None)
        client = TestClient(main_module.app)
        response = client.get("/ready")
        assert response.status_code == 503

    def test_readiness_returns_200_if_healthy(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        response = client.get("/ready")
        assert response.status_code == 200
