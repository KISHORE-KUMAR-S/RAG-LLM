from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import app.agent as agent_module


class FakeChatOllama:
    instances = []

    def __init__(self, model, temperature, timeout, max_retries):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.responses = []
        self.errors = []
        self.calls = []
        FakeChatOllama.instances.append(self)

    def invoke(self, messages):
        self.calls.append(messages)
        if self.errors:
            raise self.errors.pop(0)
        if self.responses:
            return AIMessage(content=self.responses.pop(0))
        return AIMessage(content=f"{self.model} response")


@pytest.fixture
def patched_agent(monkeypatch, test_settings):
    FakeChatOllama.instances = []
    monkeypatch.setattr(agent_module, "ChatOllama", FakeChatOllama)
    monkeypatch.setattr(agent_module, "get_settings", lambda: test_settings)
    return agent_module.ProductionAgent()


def invoke_without_trace(agent, message, thread_id="default"):
    wrapped = getattr(agent.invoke, "__wrapped__", None)
    if wrapped is not None:
        return wrapped(agent, message, thread_id=thread_id)
    return agent.invoke(message, thread_id=thread_id)


def test_agent_uses_configured_primary_and_fallback_models(patched_agent):
    primary, fallback = FakeChatOllama.instances

    assert primary.model == "primary-test-model"
    assert fallback.model == "fallback-test-model"
    assert patched_agent.max_retries == 2
    assert patched_agent.graph is not None
    assert patched_agent.checkpointer is not None


def test_agent_returns_primary_response_when_primary_succeeds(patched_agent):
    primary, fallback = FakeChatOllama.instances
    primary.responses.append("primary answer")

    result = invoke_without_trace(patched_agent, "hello", thread_id="thread-a")

    assert result == {
        "response": "primary answer",
        "model_used": "primary",
        "error": None,
    }
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0


def test_agent_uses_fallback_when_primary_fails(patched_agent):
    primary, fallback = FakeChatOllama.instances
    primary.errors.append(RuntimeError("primary down"))
    fallback.responses.append("fallback answer")

    result = invoke_without_trace(patched_agent, "hello", thread_id="thread-b")

    assert result["response"] == "fallback answer"
    assert result["model_used"] == "fallback"
    assert result["error"] is None
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1


def test_agent_returns_graceful_error_when_all_models_fail(patched_agent):
    primary, fallback = FakeChatOllama.instances
    primary.errors.append(RuntimeError("primary down"))
    fallback.errors.append(RuntimeError("fallback down"))

    result = invoke_without_trace(patched_agent, "hello", thread_id="thread-c")

    assert "having trouble processing" in result["response"]
    assert result["model_used"] == "error_handler"
    assert result["error"] == "fallback down"
