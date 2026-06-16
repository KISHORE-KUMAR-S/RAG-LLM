/**
 * Centralized Configuration
 * Validates environment variables with zod, mirroring the Python
 * pydantic-settings layer. Loaded once and reused everywhere.
 */
import "dotenv/config";
import { z } from "zod";

const boolFromEnv = (def: boolean) =>
  z
    .string()
    .optional()
    .transform((v) => (v === undefined ? def : /^(1|true|yes|on)$/i.test(v)));

const intFromEnv = (def: number) =>
  z
    .string()
    .optional()
    .transform((v) => (v === undefined ? def : parseInt(v, 10)));

const floatFromEnv = (def: number) =>
  z
    .string()
    .optional()
    .transform((v) => (v === undefined ? def : parseFloat(v)));

const strFromEnv = (def: string) =>
  z
    .string()
    .optional()
    .transform((v) => (v === undefined ? def : v));

const EnvSchema = z.object({
  // LLM Configuration
  OPENAI_API_KEY: strFromEnv(""),
  PRIMARY_MODEL: strFromEnv("llama3.2"),
  FALLBACK_MODEL: strFromEnv("llama3.2"),

  // LangSmith
  LANGCHAIN_TRACING_V2: boolFromEnv(true),
  LANGCHAIN_API_KEY: strFromEnv(""),
  LANGCHAIN_PROJECT: strFromEnv("production-rag-llm-api"),

  // Application
  APP_ENV: strFromEnv("development"),
  LOG_LEVEL: strFromEnv("INFO"),
  RATE_LIMIT: strFromEnv("20/minute"),
  CACHE_TTL_SECONDS: intFromEnv(300),
  MAX_RETRIES: intFromEnv(3),

  // RAG — LanceDB + nomic-embed-text
  RAG_ENABLED: boolFromEnv(true),
  RAG_DB_PATH: strFromEnv("./lancedb_data"),
  RAG_EMBED_MODEL: strFromEnv("nomic-embed-text"),
  RAG_OLLAMA_URL: strFromEnv("http://localhost:11434"),
  RAG_TOP_K: intFromEnv(6),
  RAG_DENSE_WEIGHT: floatFromEnv(0.7), // 0.0 = sparse-only, 1.0 = dense-only
  RAG_MAX_CONTEXT_CHARS: intFromEnv(3500), // budget injected into the LLM prompt
  // Threshold compares against RRF scores, which max out at
  // ~1/(rrf_k+1) ≈ 0.016 with rrf_k=60 — keep this well below that.
  RAG_MIN_SCORE_THRESHOLD: floatFromEnv(0.0),
  RAG_USE_TOKEN_EMBEDDINGS: boolFromEnv(false),
  RAG_INGEST_API_KEY: strFromEnv(""), // required for /ingest; disabled while unset
  ADMIN_API_KEY: strFromEnv(""), // if set, /metrics and /cache/stats require X-API-Key

  // Comma-separated browser origins allowed by CORS. In production set this to
  // your deployed frontend URL, e.g. "http://<ec2-public-dns>:5174".
  CORS_ALLOW_ORIGINS: strFromEnv(
    "http://localhost:5173,http://127.0.0.1:5173," +
      "http://localhost:5174,http://127.0.0.1:5174",
  ),
});

export interface Settings {
  openaiApiKey: string;
  primaryModel: string;
  fallbackModel: string;

  langchainTracingV2: boolean;
  langchainApiKey: string;
  langchainProject: string;

  appEnv: string;
  logLevel: string;
  rateLimit: string;
  cacheTtlSeconds: number;
  maxRetries: number;

  ragEnabled: boolean;
  ragDbPath: string;
  ragEmbedModel: string;
  ragOllamaUrl: string;
  ragTopK: number;
  ragDenseWeight: number;
  ragMaxContextChars: number;
  ragMinScoreThreshold: number;
  ragUseTokenEmbeddings: boolean;
  ragIngestApiKey: string;
  adminApiKey: string;

  corsAllowOrigins: string;
  corsOriginsList: string[];
  isProduction: boolean;
}

let _cached: Settings | null = null;

/** Cached settings instance - loaded once, reused everywhere. */
export function getSettings(): Settings {
  if (_cached) return _cached;

  const env = EnvSchema.parse(process.env);
  const corsOriginsList = env.CORS_ALLOW_ORIGINS.split(",")
    .map((o) => o.trim())
    .filter(Boolean);

  _cached = {
    openaiApiKey: env.OPENAI_API_KEY,
    primaryModel: env.PRIMARY_MODEL,
    fallbackModel: env.FALLBACK_MODEL,

    langchainTracingV2: env.LANGCHAIN_TRACING_V2,
    langchainApiKey: env.LANGCHAIN_API_KEY,
    langchainProject: env.LANGCHAIN_PROJECT,

    appEnv: env.APP_ENV,
    logLevel: env.LOG_LEVEL,
    rateLimit: env.RATE_LIMIT,
    cacheTtlSeconds: env.CACHE_TTL_SECONDS,
    maxRetries: env.MAX_RETRIES,

    ragEnabled: env.RAG_ENABLED,
    ragDbPath: env.RAG_DB_PATH,
    ragEmbedModel: env.RAG_EMBED_MODEL,
    ragOllamaUrl: env.RAG_OLLAMA_URL,
    ragTopK: env.RAG_TOP_K,
    ragDenseWeight: env.RAG_DENSE_WEIGHT,
    ragMaxContextChars: env.RAG_MAX_CONTEXT_CHARS,
    ragMinScoreThreshold: env.RAG_MIN_SCORE_THRESHOLD,
    ragUseTokenEmbeddings: env.RAG_USE_TOKEN_EMBEDDINGS,
    ragIngestApiKey: env.RAG_INGEST_API_KEY,
    adminApiKey: env.ADMIN_API_KEY,

    corsAllowOrigins: env.CORS_ALLOW_ORIGINS,
    corsOriginsList,
    isProduction: env.APP_ENV === "production",
  };
  return _cached;
}
