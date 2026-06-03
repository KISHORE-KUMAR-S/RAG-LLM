# tests/test_monitoring_manual.py

import json
import time

from app.monitoring import (
    get_logger,
    MetricsCollector,
    RequestTimer,
)


def print_section(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def record_and_print(
    metrics: MetricsCollector,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    cache_hit: bool = False,
    error: bool = False,
):
    metrics.record_request(
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=cache_hit,
        error=error,
    )

    print(
        json.dumps(
            {
                "latency_ms": round(latency_ms, 2),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_hit": cache_hit,
                "error": error,
            },
            indent=2,
        )
    )


def main():
    logger = get_logger()
    metrics = MetricsCollector()

    # ------------------------------------------------------------------
    # Structured Logging
    # ------------------------------------------------------------------

    print_section("STRUCTURED LOGGING TEST")

    logger.info(
        "Application started",
        extra={
            "extra_data": {
                "environment": "development",
                "version": "1.0.0",
            }
        },
    )

    logger.info(
        "Cache hit",
        extra={
            "extra_data": {
                "query": "What is Python?",
                "cache_hit": True,
            }
        },
    )

    logger.warning(
        "Rate limit warning",
        extra={
            "extra_data": {
                "client_ip": "127.0.0.1",
            }
        },
    )

    try:
        raise RuntimeError("Simulated provider failure")
    except Exception:
        logger.exception("Provider request failed")

    # ------------------------------------------------------------------
    # Request Timer
    # ------------------------------------------------------------------

    print_section("REQUEST TIMER TEST")

    with RequestTimer() as timer:
        time.sleep(0.25)

    print(
        json.dumps(
            {
                "elapsed_ms": round(timer.elapsed_ms, 2),
            },
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # Metrics Collection
    # ------------------------------------------------------------------

    print_section("METRICS COLLECTION")

    with RequestTimer() as timer:
        time.sleep(0.10)

    print("\nRequest #1")
    record_and_print(
        metrics,
        latency_ms=timer.elapsed_ms,
        input_tokens=120,
        output_tokens=60,
        cache_hit=True,
    )

    with RequestTimer() as timer:
        time.sleep(0.20)

    print("\nRequest #2")
    record_and_print(
        metrics,
        latency_ms=timer.elapsed_ms,
        input_tokens=250,
        output_tokens=100,
        cache_hit=False,
    )

    with RequestTimer() as timer:
        time.sleep(0.15)

    print("\nRequest #3")
    record_and_print(
        metrics,
        latency_ms=timer.elapsed_ms,
        input_tokens=300,
        output_tokens=150,
        cache_hit=False,
        error=True,
    )

    print("\nRecording rate limit event...")
    metrics.record_rate_limit()

    print("Recording provider failure...")
    metrics.record_provider_failure()

    # ------------------------------------------------------------------
    # Metrics Summary
    # ------------------------------------------------------------------

    print_section("METRICS SUMMARY")

    print(
        json.dumps(
            metrics.summary,
            indent=2,
        )
    )

    print_section("TEST COMPLETE")


if __name__ == "__main__":
    main()