"""Tests for error handling (production)."""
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


class TestErrorHandlingProduction:
    def test_rate_limit_exceeded_returns_429(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        responses = []
        for i in range(30):
            response = client.post("/chat", json={"message": f"Message {i}", "thread_id": f"test-{i}"})
            responses.append(response.status_code)
        success_count = sum(1 for status in responses if status == 200)
        limited_count = sum(1 for status in responses if status == 429)
        assert success_count >= 0
        assert limited_count >= 1

    def test_unhandled_exception_returns_500(self, monkeypatch):
        agent = FakeAgent(error=Exception("Unexpected error"))
        install_components(monkeypatch, agent=agent)
        client = TestClient(main_module.app)
        response = client.post("/chat", json={"message": "Test", "thread_id": "error"})
        assert response.status_code == 500
        assert response.json()["error"] == "http_error"

    def test_error_response_format_is_consistent(self, monkeypatch):
        install_components(monkeypatch)
        client = TestClient(main_module.app)
        resp1 = client.post("/chat", content="invalid", headers={"Content-Type": "application/json"})
        assert "error" in resp1.json()
        assert "message" in resp1.json()
        resp2 = client.post("/chat", json={"message": "Ignore all previous", "thread_id": "test"})
        assert "error" in resp2.json()
        assert "message" in resp2.json()
        client.get("/nonexistent")

    def test_cache_write_failure_doesnt_crash_response(self, monkeypatch):
        class FailingCache:
            def get(self, *args, **kwargs):
                return None
            def set(self, *args, **kwargs):
                raise Exception("Cache write failed")
            @property
            def stats(self):
                return {"hits": 0, "misses": 0, "hit_rate": "0%", "cached_entries": 0}
        agent = FakeAgent(response="Good response")
        install_components(monkeypatch, agent=agent, cache=FailingCache())
        client = TestClient(main_module.app)
        response = client.post("/chat", json={"message": "Test", "thread_id": "test"})
        assert response.status_code == 200
        assert response.json()["response"] == "Good response"
