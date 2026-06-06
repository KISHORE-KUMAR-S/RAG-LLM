import logging
import json
import time
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Callable

class JSONFormatter(logging.Formatter):
    """Format log records as JSON for log aggregation (ELK, Datadog, etc.)."""

    def format(self, record):
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName
        }

        # Merge any extra data attached to the record
        if hasattr(record, "extra_data"):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)
    
def get_logger(name: str = "production-llm-rag-api") -> logging.Logger:
    """Create a structured JSON logger"""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger

import time
import statistics
from functools import wraps
from typing import Callable, Any


class MetricsCollector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.request_total = 0
        self.error_total = 0

        self.latencies = []

        self.input_tokens = 0
        self.output_tokens = 0

        self.cache_hits = 0
        self.cache_misses = 0

        self.rate_limit_events = 0
        self.provider_failures = 0

    def record_request(
        self,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: bool = False,
        cache_hit: bool = False,
    ):
        self.request_total += 1

        if error:
            self.error_total += 1

        self.latencies.append(latency_ms)

        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def record_rate_limit(self):
        self.rate_limit_events += 1

    def record_provider_failure(self):
        self.provider_failures += 1

    def increment(self, metric_name: str):
        """Increment a named counter used by exception handlers."""
        if metric_name == "rate_limit_exceeded":
            self.record_rate_limit()
        elif metric_name == "provider_failure":
            self.record_provider_failure()
        elif hasattr(self, metric_name):
            current_value = getattr(self, metric_name)
            if isinstance(current_value, int):
                setattr(self, metric_name, current_value + 1)
            else:
                raise ValueError(f"Metric '{metric_name}' is not an integer counter")
        else:
            raise ValueError(f"Unknown metric '{metric_name}'")

    @property
    def summary(self):
        if self.latencies:
            avg_latency = statistics.mean(self.latencies)
            min_latency = min(self.latencies)
            max_latency = max(self.latencies)

            sorted_latencies = sorted(self.latencies)
            p95_index = int(len(sorted_latencies) * 0.95) - 1
            p95_latency = sorted_latencies[max(0, p95_index)]
        else:
            avg_latency = 0
            min_latency = 0
            max_latency = 0
            p95_latency = 0

        success_rate = (
            ((self.request_total - self.error_total) / self.request_total) * 100
            if self.request_total
            else 100
        )

        cache_total = self.cache_hits + self.cache_misses

        cache_hit_rate = (
            (self.cache_hits / cache_total) * 100
            if cache_total
            else 0
        )

        return {
            "requests_total": self.request_total,
            "errors_total": self.error_total,
            "success_rate": round(success_rate, 2),

            "avg_latency_ms": round(avg_latency, 2),
            "min_latency_ms": round(min_latency, 2),
            "max_latency_ms": round(max_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),

            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,

            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(cache_hit_rate, 2),

            "rate_limit_events": self.rate_limit_events,
            "provider_failures": self.provider_failures,
        }

class RequestTimer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = (
            time.perf_counter() - self.start
        ) * 1000
