/**
 * In-memory response cache with TTL.
 *
 * In production, replace this with Redis for:
 *   - Persistence across restarts
 *   - Shared cache across multiple instances
 *   - Built-in TTL management
 *
 * Node is single-threaded for JS execution, so no explicit lock is needed
 * (unlike the Python threading.RLock version).
 */
import { createHash } from "node:crypto";

interface CacheEntry {
  response: string;
  timestamp: number; // seconds
  query: string;
  thread_id: string;
}

export interface CacheStats {
  hits: number;
  misses: number;
  hit_rate: string;
  cached_entries: number;
}

export class ResponseCache {
  private readonly ttl: number;
  private readonly cache = new Map<string, CacheEntry>();
  private hits = 0;
  private misses = 0;

  constructor(ttlSeconds = 300) {
    this.ttl = ttlSeconds;
  }

  /** Create a cache key from the normalized thread and query. */
  private makeKey(query: string, threadId = "default"): string {
    const normalized = query.toLowerCase().trim();
    const normalizedThread = threadId.toLowerCase().trim();
    return createHash("sha256")
      .update(`${normalizedThread}:${normalized}`)
      .digest("hex");
  }

  /** Get cached response if present and unexpired; null on miss. */
  get(query: string, threadId = "default"): string | null {
    const key = this.makeKey(query, threadId);
    const entry = this.cache.get(key);
    if (entry) {
      if (Date.now() / 1000 - entry.timestamp < this.ttl) {
        this.hits += 1;
        return entry.response;
      }
      this.cache.delete(key); // expired
    }
    this.misses += 1;
    return null;
  }

  /** Cache a response. */
  set(query: string, response: string, threadId = "default"): void {
    const key = this.makeKey(query, threadId);
    this.cache.set(key, {
      response,
      timestamp: Date.now() / 1000,
      query,
      thread_id: threadId,
    });
  }

  /** Cache performance statistics. */
  get stats(): CacheStats {
    const total = this.hits + this.misses;
    const hitRate = total > 0 ? this.hits / total : 0.0;
    return {
      hits: this.hits,
      misses: this.misses,
      hit_rate: `${(hitRate * 100).toFixed(1)}%`,
      cached_entries: this.cache.size,
    };
  }
}
