/**
 * API Requests and Response Models
 * Zod schemas for input validation + TypeScript types for responses,
 * mirroring the Python pydantic models.
 */
import { z } from "zod";

/** A single retrieved chunk surfaced to the caller for transparency. */
export interface RAGSource {
  doc_id: string;
  start_char: number;
  end_char: number;
  score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
  text_preview: string; // first 200 chars of the chunk (not the full text)
}

/** Incoming chat request. */
export const ChatRequestSchema = z.object({
  message: z.string().min(1).max(10000),
  thread_id: z.string().default("default"),
  rag_doc_filter: z.string().nullish().transform((v) => v ?? null),
});
export type ChatRequest = z.infer<typeof ChatRequestSchema>;

/** Chat response returned to the client. */
export interface ChatResponse {
  response: string;
  thread_id: string;
  model_used: string;
  cached: boolean;
  processing_time_ms: number;
  rag_sources: RAGSource[];
  timestamp: string;
}

/** Health check response. */
export interface HealthResponse {
  status: string;
  environment: string;
  version: string;
  checks: Record<string, boolean>;
}

/** Metrics endpoint response. */
export interface MetricResponse {
  total_requests: number;
  total_errors: number;
  error_rate: string;
  avg_latency_ms: number;
  cache_hit_rate: string;
  total_input_tokens: number;
  total_output_tokens: number;
  rag_retrievals: number;
  rag_avg_chunks_used: number;
}

/** Standard error response. */
export interface ErrorResponse {
  error: string;
  message?: string | null;
  detail?: string | null;
  request_id?: string | null;
}

/** Request body for the document ingestion admin endpoint. */
export const IngestRequestSchema = z.object({
  text: z.string().min(1),
  doc_id: z.string().nullish().transform((v) => v ?? null),
  metadata: z.record(z.any()).default({}),
});
export type IngestRequest = z.infer<typeof IngestRequestSchema>;

/** Response from the document ingestion endpoint. */
export interface IngestResponse {
  doc_id: string;
  chunks_indexed: number;
  elapsed_seconds: number;
  success: boolean;
  errors: string[];
}
