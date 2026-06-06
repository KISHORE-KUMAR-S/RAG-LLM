import time
from concurrent.futures import ThreadPoolExecutor

from app.cache import ResponseCache


def test_cache_returns_none_on_miss_and_tracks_stats():
    cache = ResponseCache(ttl_seconds=60)

    assert cache.get("What is Python?", thread_id="demo") is None

    assert cache.stats == {
        "hits": 0,
        "misses": 1,
        "hit_rate": "0.0%",
        "cached_entries": 0,
    }


def test_cache_normalizes_query_and_thread_id():
    cache = ResponseCache(ttl_seconds=60)

    cache.set("  What is Python?  ", "answer", thread_id="Demo")

    assert cache.get("what is python?", thread_id="demo") == "answer"
    assert cache.stats["hits"] == 1


def test_cache_isolates_same_query_by_thread_id():
    cache = ResponseCache(ttl_seconds=60)

    cache.set("What is LangGraph?", "thread-a-answer", thread_id="thread-a")
    cache.set("What is LangGraph?", "thread-b-answer", thread_id="thread-b")

    assert cache.get("What is LangGraph?", thread_id="thread-a") == "thread-a-answer"
    assert cache.get("What is LangGraph?", thread_id="thread-b") == "thread-b-answer"


def test_cache_expires_entries_after_ttl():
    cache = ResponseCache(ttl_seconds=0.01)
    cache.set("short lived", "value", thread_id="demo")

    time.sleep(0.02)

    assert cache.get("short lived", thread_id="demo") is None
    assert cache.stats["cached_entries"] == 0


def test_cache_thread_safe_reads_and_writes():
    cache = ResponseCache(ttl_seconds=60)

    def write_and_read(index: int):
        thread_id = f"thread-{index % 5}"
        query = f"query-{index}"
        response = f"response-{index}"
        cache.set(query, response, thread_id=thread_id)
        return cache.get(query, thread_id=thread_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write_and_read, range(50)))

    assert results == [f"response-{index}" for index in range(50)]
    assert cache.stats["hits"] == 50
    assert cache.stats["cached_entries"] == 50
