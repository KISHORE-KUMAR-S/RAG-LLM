import hashlib
import threading
import time
from typing import Optional

class ResponseCache:
    """
    In-memory response cache with TTL (time-to-live)
    
    In production, replace this with Redis for:
        - Persistence across restarts
        - Shared cache across multiple instances
        - Built-in TTL management
    """

    def __init__(self, ttl_seconds: int = 300):
        self.ttl = ttl_seconds
        self._cache: dict[str, dict] = {}
        self._hits = 0
        self._misses = 0
        self._lock = threading.RLock()

    def _make_key(self, query: str, thread_id: str = "default") -> str:
        """Create a cache key from the normalized thread and query."""
        normalized = query.lower().strip()
        normalized_thread = thread_id.lower().strip()
        return hashlib.sha256(f"{normalized_thread}:{normalized}".encode()).hexdigest()
    
    # 'What is Python?' and 'what is python?'
    def get(self, query: str, thread_id: str = "default") -> Optional[str]:
        """
        Get cached response if it exists and hasn't expired.
        Returns None on cache miss.
        """

        key = self._make_key(query, thread_id)

        with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                # Check TTL
                if time.time() - entry['timestamp'] < self.ttl:
                    self._hits += 1
                    return entry['response']
                else:
                    # Expired - remove it
                    del self._cache[key]

            self._misses += 1
        return None
    
    def set(self, query: str, response: str, thread_id: str = "default") -> None:
        """Cache a response"""
        key = self._make_key(query, thread_id)
        with self._lock:
            self._cache[key] = {
                "response": response,
                "timestamp": time.time(),
                "query": query,
                "thread_id": thread_id,
            }

    @property
    def stats(self) -> dict:
        """Cache performance statistics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0.0

            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": f"{hit_rate:.1%}",
                "cached_entries": len(self._cache)
            }
