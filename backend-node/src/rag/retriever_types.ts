import { createHash } from "node:crypto";

export const COL_ID = "id";
export const COL_DOC_ID = "doc_id";
export const COL_TEXT = "text";
export const COL_EMBED = "embedding";
export const COL_START = "start_char";
export const COL_END = "end_char";
export const COL_TOKENS = "token_count";
export const COL_META = "metadata_json";

export interface RetrievedChunk {
  text: string;
  doc_id: string;
  start_char: number;
  end_char: number;
  score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
  metadata: Record<string, unknown>;
}

export interface SearchRow {
  [COL_ID]: string;
  [COL_TEXT]: string;
  [COL_DOC_ID]: string;
  [COL_START]: number;
  [COL_END]: number;
  [COL_TOKENS]: number;
  [COL_META]: string;
  score: number;
  source: string;
}

export interface FusedRow extends SearchRow {
  rrf_score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
}

const DOC_ID_RE = /^[\w .-]+$/;

export function safeDocId(docId: string): string {
  if (!DOC_ID_RE.test(docId)) throw new Error(`Invalid doc_id: ${docId}`);
  return docId;
}

export function chunkId(docId: string, start: number, end: number): string {
  return createHash("md5").update(`${docId}:${start}:${end}`).digest("hex");
}

export function toRetrieved(raw: FusedRow): RetrievedChunk {
  let metadata: Record<string, unknown> = {};
  try {
    metadata = JSON.parse(raw[COL_META] || "{}");
  } catch {
    metadata = {};
  }
  return {
    text: raw[COL_TEXT],
    doc_id: raw[COL_DOC_ID],
    start_char: raw[COL_START],
    end_char: raw[COL_END],
    score: raw.rrf_score,
    dense_rank: raw.dense_rank,
    sparse_rank: raw.sparse_rank,
    metadata,
  };
}
