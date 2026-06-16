import { Router } from "express";

import {
  requireAdminKey,
  HttpError,
  errorBody,
  metrics,
  cache,
  wrap,
} from "../state.js";

const router = Router();

router.get(
  "/metrics",
  wrap(async (req, res) => {
    requireAdminKey(req.header("x-api-key") ?? undefined);
    if (metrics == null) throw new HttpError(503, "Metrics collector not initialised.");
    const summary = metrics.summary;
    const total = summary.requests_total;
    const errors = summary.errors_total;
    const errorRate = total ? (errors / total) * 100 : 0;
    res.json({
      total_requests: total,
      total_errors: errors,
      error_rate: `${errorRate.toFixed(2)}%`,
      avg_latency_ms: summary.avg_latency_ms,
      cache_hit_rate: `${summary.cache_hit_rate.toFixed(2)}%`,
      total_input_tokens: summary.input_tokens,
      total_output_tokens: summary.output_tokens,
      rag_retrievals: summary.rag_retrievals,
      rag_avg_chunks_used: summary.rag_avg_chunks_used,
    });
  }),
);

router.get(
  "/cache/stats",
  wrap(async (req, res) => {
    requireAdminKey(req.header("x-api-key") ?? undefined);
    if (cache == null) throw new HttpError(503, "Cache not initialised.");
    res.json(cache.stats);
  }),
);

export default router;
