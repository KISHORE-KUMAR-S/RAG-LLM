/**
 * Monitoring: structured JSON logging + metrics collection.
 * Mirrors the Python app/monitoring.py module.
 */

type LogLevel = "INFO" | "WARNING" | "ERROR";

/** Emit one JSON log line for log aggregation (ELK, Datadog, etc.). */
class JSONLogger {
  constructor(private readonly name: string) {}

  private emit(
    level: LogLevel,
    message: string,
    extra?: Record<string, unknown>,
  ): void {
    const obj: Record<string, unknown> = {
      timestamp: new Date().toISOString(),
      level,
      message,
      module: this.name,
    };
    if (extra) Object.assign(obj, extra);
    // eslint-disable-next-line no-console
    console.log(JSON.stringify(obj));
  }

  info(message: string, extra?: Record<string, unknown>): void {
    this.emit("INFO", message, extra);
  }
  warning(message: string, extra?: Record<string, unknown>): void {
    this.emit("WARNING", message, extra);
  }
  error(message: string, extra?: Record<string, unknown>): void {
    this.emit("ERROR", message, extra);
  }
  exception(message: string, extra?: Record<string, unknown>): void {
    this.emit("ERROR", message, extra);
  }
}

const _loggers = new Map<string, JSONLogger>();

/** Create (or reuse) a structured JSON logger. */
export function getLogger(name = "production-llm-rag-api"): JSONLogger {
  let logger = _loggers.get(name);
  if (!logger) {
    logger = new JSONLogger(name);
    _loggers.set(name, logger);
  }
  return logger;
}

export interface MetricsSummary {
  requests_total: number;
  errors_total: number;
  success_rate: number;
  avg_latency_ms: number;
  min_latency_ms: number;
  max_latency_ms: number;
  p95_latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_hits: number;
  cache_misses: number;
  cache_hit_rate: number;
  rate_limit_events: number;
  provider_failures: number;
  rag_retrievals: number;
  rag_avg_chunks_used: number;
  rag_fallbacks: number;
}

export class MetricsCollector {
  private requestTotal = 0;
  private errorTotal = 0;
  private latencies: number[] = [];
  private inputTokens = 0;
  private outputTokens = 0;
  private cacheHits = 0;
  private cacheMisses = 0;
  private rateLimitEvents = 0;
  private providerFailures = 0;
  // RAG-specific counters
  private ragRetrievals = 0; // times RAG was attempted
  private ragChunksUsedTotal = 0; // cumulative chunks injected into prompts
  private ragFallbacks = 0; // times RAG failed and fell back to bare query

  recordRequest(opts: {
    latencyMs: number;
    inputTokens?: number;
    outputTokens?: number;
    error?: boolean;
    cacheHit?: boolean;
  }): void {
    const {
      latencyMs,
      inputTokens = 0,
      outputTokens = 0,
      error = false,
      cacheHit = false,
    } = opts;
    this.requestTotal += 1;
    if (error) this.errorTotal += 1;
    this.latencies.push(latencyMs);
    this.inputTokens += inputTokens;
    this.outputTokens += outputTokens;
    if (cacheHit) this.cacheHits += 1;
    else this.cacheMisses += 1;
  }

  /** Call once per request where RAG context was successfully injected. */
  recordRagRetrieval(chunksUsed: number): void {
    this.ragRetrievals += 1;
    this.ragChunksUsedTotal += chunksUsed;
  }

  /** Call when RAG retrieval fails and the query is sent unaugmented. */
  recordRagFallback(): void {
    this.ragFallbacks += 1;
  }

  recordRateLimit(): void {
    this.rateLimitEvents += 1;
  }

  recordProviderFailure(): void {
    this.providerFailures += 1;
  }

  /** Increment a named counter used by exception handlers. */
  increment(metricName: string): void {
    if (metricName === "rate_limit_exceeded") this.recordRateLimit();
    else if (metricName === "provider_failure") this.recordProviderFailure();
    else throw new Error(`Unknown metric '${metricName}'`);
  }

  get summary(): MetricsSummary {
    let avg = 0;
    let min = 0;
    let max = 0;
    let p95 = 0;
    if (this.latencies.length) {
      avg =
        this.latencies.reduce((a, b) => a + b, 0) / this.latencies.length;
      min = Math.min(...this.latencies);
      max = Math.max(...this.latencies);
      const sorted = [...this.latencies].sort((a, b) => a - b);
      const p95Index = Math.floor(sorted.length * 0.95) - 1;
      p95 = sorted[Math.max(0, p95Index)];
    }

    const successRate = this.requestTotal
      ? ((this.requestTotal - this.errorTotal) / this.requestTotal) * 100
      : 100;
    const cacheTotal = this.cacheHits + this.cacheMisses;
    const cacheHitRate = cacheTotal ? (this.cacheHits / cacheTotal) * 100 : 0;
    const ragAvgChunks = this.ragRetrievals
      ? this.ragChunksUsedTotal / this.ragRetrievals
      : 0.0;

    const r = (n: number) => Math.round(n * 100) / 100;

    return {
      requests_total: this.requestTotal,
      errors_total: this.errorTotal,
      success_rate: r(successRate),

      avg_latency_ms: r(avg),
      min_latency_ms: r(min),
      max_latency_ms: r(max),
      p95_latency_ms: r(p95),

      input_tokens: this.inputTokens,
      output_tokens: this.outputTokens,
      total_tokens: this.inputTokens + this.outputTokens,

      cache_hits: this.cacheHits,
      cache_misses: this.cacheMisses,
      cache_hit_rate: r(cacheHitRate),

      rate_limit_events: this.rateLimitEvents,
      provider_failures: this.providerFailures,

      // RAG telemetry
      rag_retrievals: this.ragRetrievals,
      rag_avg_chunks_used: r(ragAvgChunks),
      rag_fallbacks: this.ragFallbacks,
    };
  }
}

/** Wall-clock timer in milliseconds. */
export class RequestTimer {
  private start = 0;
  elapsedMs = 0;

  begin(): this {
    this.start = performance.now();
    return this;
  }

  end(): void {
    this.elapsedMs = performance.now() - this.start;
  }
}
