import { timingSafeEqual } from "node:crypto";
import { type Request, type Response, type NextFunction } from "express";

import { getSettings } from "./config.js";
import { SecurityPipeline } from "./security/index.js";
import { ResponseCache } from "./cache.js";
import { getLogger, MetricsCollector, RequestTimer } from "./monitoring.js";
import { ProductionAgent } from "./agent.js";
import { LanceRetriever } from "./rag/retriever.js";
import { ContextBuilder } from "./rag/contextBuilder.js";
import type { ErrorResponse, HealthResponse, RAGSource } from "./models.js";

const VERSION = "1.0.0";

interface Logger {
  info(message: string, extra?: Record<string, unknown>): void;
  warning(message: string, extra?: Record<string, unknown>): void;
  error(message: string, extra?: Record<string, unknown>): void;
  exception(message: string, extra?: Record<string, unknown>): void;
}

export const logger: Logger = getLogger();

export let security: SecurityPipeline;
export let cache: ResponseCache;
export let metrics: MetricsCollector;
export let agent: ProductionAgent;
export let ragRetriever: LanceRetriever | null = null;
export let ragContextBuilder: ContextBuilder | null = null;

export function setComponents(c: {
  security?: SecurityPipeline | null;
  cache?: ResponseCache | null;
  metrics?: MetricsCollector | null;
  agent?: ProductionAgent | null;
  ragRetriever?: LanceRetriever | null;
  ragContextBuilder?: ContextBuilder | null;
}): void {
  if ("security" in c) security = c.security as SecurityPipeline;
  if ("cache" in c) cache = c.cache as ResponseCache;
  if ("metrics" in c) metrics = c.metrics as MetricsCollector;
  if ("agent" in c) agent = c.agent as ProductionAgent;
  if ("ragRetriever" in c) ragRetriever = c.ragRetriever ?? null;
  if ("ragContextBuilder" in c) ragContextBuilder = c.ragContextBuilder ?? null;
}

export function apiKeyMatches(provided: string | undefined, expected: string): boolean {
  if (!provided || !expected) return false;
  const a = Buffer.from(provided);
  const b = Buffer.from(expected);
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
}

export class HttpError extends Error {
  constructor(
    public statusCode: number,
    public detail: string,
  ) {
    super(detail);
  }
}

export function requireAdminKey(xApiKey: string | undefined): void {
  const expected = getSettings().adminApiKey;
  if (expected && !apiKeyMatches(xApiKey, expected)) {
    throw new HttpError(401, "Invalid or missing API key.");
  }
}

export function errorBody(error: string, message?: string, detail?: string): ErrorResponse {
  return { error, message: message ?? null, detail: detail ?? null };
}

export function estimateTokens(text: string): number {
  return Math.floor(text.split(/\s+/).filter(Boolean).length * 1.3);
}

export function parseRateLimit(spec: string): { windowMs: number; limit: number } {
  const [countStr, unit] = spec.split("/");
  const limit = parseInt(countStr, 10) || 20;
  const unitMs: Record<string, number> = {
    second: 1000,
    minute: 60_000,
    hour: 3_600_000,
    day: 86_400_000,
  };
  const windowMs = unitMs[(unit || "minute").trim().toLowerCase()] ?? 60_000;
  return { windowMs, limit };
}

export function buildHealth(): HealthResponse {
  const settings = getSettings();
  const checks: Record<string, boolean> = {
    security: security != null,
    cache: cache != null,
    metrics: metrics != null,
    agent: agent != null,
    rag_retriever: ragRetriever != null,
  };
  return {
    status: Object.values(checks).every(Boolean) ? "healthy" : "starting",
    environment: settings.appEnv,
    version: VERSION,
    checks,
  };
}

export function buildRagSources(
  usedChunks: { doc_id: string; start_char: number; end_char: number; score: number; dense_rank: number | null; sparse_rank: number | null; text: string }[],
): RAGSource[] {
  return usedChunks.map((c) => ({
    doc_id: c.doc_id,
    start_char: c.start_char,
    end_char: c.end_char,
    score: Math.round(c.score * 10000) / 10000,
    dense_rank: c.dense_rank,
    sparse_rank: c.sparse_rank,
    text_preview: c.text.slice(0, 200),
  }));
}

export function sse(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

type AsyncHandler = (req: Request, res: Response) => Promise<void>;
export function wrap(fn: AsyncHandler) {
  return (req: Request, res: Response, next: NextFunction) =>
    fn(req, res).catch(next);
}
