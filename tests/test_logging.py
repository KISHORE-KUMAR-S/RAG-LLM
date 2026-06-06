import json
import logging
import time

import pytest

from app.monitoring import JSONFormatter, MetricsCollector, RequestTimer, get_logger


def test_json_formatter_outputs_structured_json():
    formatter = JSONFormatter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request complete",
        args=(),
        exc_info=None,
    )
    record.extra_data = {"thread_id": "demo-1", "cache_hit": True}

    payload = json.loads(formatter.format(record))

    assert payload["level"] == "INFO"
    assert payload["message"] == "request complete"
    assert payload["thread_id"] == "demo-1"
    assert payload["cache_hit"] is True
    assert "timestamp" in payload


def test_get_logger_reuses_single_configured_logger():
    logger_a = get_logger("test-logger")
    logger_b = get_logger("test-logger")

    assert logger_a is logger_b
    assert len(logger_a.handlers) == 1
    assert isinstance(logger_a.handlers[0].formatter, JSONFormatter)


def test_metrics_collector_records_summary():
    metrics = MetricsCollector()

    metrics.record_request(
        latency_ms=100,
        input_tokens=10,
        output_tokens=5,
        cache_hit=True,
    )
    metrics.record_request(
        latency_ms=200,
        input_tokens=20,
        output_tokens=10,
        cache_hit=False,
        error=True,
    )
    metrics.record_rate_limit()
    metrics.record_provider_failure()

    summary = metrics.summary

    assert summary["requests_total"] == 2
    assert summary["errors_total"] == 1
    assert summary["success_rate"] == 50
    assert summary["avg_latency_ms"] == 150
    assert summary["input_tokens"] == 30
    assert summary["output_tokens"] == 15
    assert summary["cache_hits"] == 1
    assert summary["cache_misses"] == 1
    assert summary["cache_hit_rate"] == 50
    assert summary["rate_limit_events"] == 1
    assert summary["provider_failures"] == 1


def test_metrics_increment_known_counters():
    metrics = MetricsCollector()

    metrics.increment("rate_limit_exceeded")
    metrics.increment("provider_failure")
    metrics.increment("request_total")

    assert metrics.rate_limit_events == 1
    assert metrics.provider_failures == 1
    assert metrics.request_total == 1


def test_metrics_increment_rejects_unknown_counter():
    metrics = MetricsCollector()

    with pytest.raises(ValueError, match="Unknown metric"):
        metrics.increment("does_not_exist")


def test_request_timer_measures_elapsed_milliseconds():
    with RequestTimer() as timer:
        time.sleep(0.01)

    assert timer.elapsed_ms >= 1
