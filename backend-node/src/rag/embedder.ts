/**
 * Late-chunking embedder: embed full document, pool per chunk boundary.
 * Requires a token-level embedding model (not pooled-only models).
 *
 * Mirrors the Python app/rag/embedder.py; numpy math is implemented inline.
 */

export interface ChunkEmbedding {
  text: string;
  embedding: number[];
  start_char: number;
  end_char: number;
  doc_id: string;
  metadata: Record<string, unknown>;
  token_count: number; // estimated; stored in LanceDB for budget queries
}

// ── Vector helpers (replace numpy) ──────────────────────────────────────────
function l2norm(v: number[]): number {
  let s = 0;
  for (const x of v) s += x * x;
  return Math.sqrt(s);
}

function normalize(v: number[]): number[] {
  const n = l2norm(v);
  return n > 0 ? v.map((x) => x / n) : v;
}

/**
 * Implements late-chunking: embed the full document at token level,
 * then pool embeddings over chunk spans. Each chunk embedding retains
 * cross-document context that naive per-chunk embedding loses.
 */
export class LateChunkingEmbedder {
  private readonly modelName: string;
  private readonly baseUrl: string;
  private readonly maxDocTokens: number;

  constructor(opts?: {
    modelName?: string;
    ollamaBaseUrl?: string;
    maxDocTokens?: number;
  }) {
    this.modelName = opts?.modelName ?? "nomic-embed-text";
    this.baseUrl = opts?.ollamaBaseUrl ?? "http://localhost:11434";
    this.maxDocTokens = opts?.maxDocTokens ?? 2048;
  }

  private truncate(text: string): string {
    const maxChars = this.maxDocTokens * 4;
    return text.slice(0, maxChars);
  }

  private async embedRequest(inputs: string[], timeoutMs: number): Promise<number[][]> {
    // Must use /api/embed: it returns L2-normalized vectors. The legacy
    // /api/embeddings endpoint returns unnormalized vectors (norm ~20),
    // which would dominate the 0.8/0.2 blend below.
    const controller = new AbortController();
    const t = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(`${this.baseUrl}/api/embed`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: this.modelName, input: inputs }),
        signal: controller.signal,
      });
      if (!res.ok) {
        throw new Error(`Ollama /api/embed returned ${res.status}`);
      }
      const data = (await res.json()) as { embeddings: number[][] };
      return data.embeddings;
    } finally {
      clearTimeout(t);
    }
  }

  private async embedSingle(text: string): Promise<number[]> {
    const [vec] = await this.embedRequest([this.truncate(text)], 60_000);
    return vec;
  }

  /** Embed a retrieval query. Normalized to match stored chunk vectors. */
  async embedQuery(query: string): Promise<number[]> {
    // nomic-embed-text is trained with task prefixes; query and document
    // prefixes must pair up or retrieval quality degrades.
    const vec = await this.embedSingle(`search_query: ${query}`);
    return normalize(vec);
  }

  private async embedBatch(
    texts: string[],
    batchSize = 64,
  ): Promise<number[][]> {
    // Ollama /api/embed returns 400 for empty inputs and can choke on
    // very large payloads — keep inputs non-empty and split into batches.
    const truncated = texts.map((t) => this.truncate(t));
    const results: number[][] = [];
    for (let i = 0; i < truncated.length; i += batchSize) {
      const batch = truncated.slice(i, i + batchSize);
      const embeddings = await this.embedRequest(batch, 300_000);
      results.push(...embeddings);
    }
    return results;
  }

  async embedDocumentWithChunks(
    text: string,
    chunkBoundaries: [number, number][],
    docId: string,
    metadata: Record<string, unknown> = {},
  ): Promise<ChunkEmbedding[]> {
    const docEmbedding = await this.embedSingle(`search_document: ${text}`);

    // Empty/whitespace chunks would 400 the embed API and carry no signal
    const boundaries = chunkBoundaries.filter(([s, e]) =>
      text.slice(s, e).trim(),
    );

    const contextualizedInputs: string[] = [];
    const contextWindows: number[] = [];
    for (const [start, end] of boundaries) {
      const chunkText = text.slice(start, end);
      const contextStart = Math.max(0, start - 512);
      const contextPrefix = text.slice(contextStart, start).trim();
      contextWindows.push(contextPrefix.length);
      if (contextPrefix) {
        contextualizedInputs.push(
          `search_document: [Context]: ${contextPrefix}\n\n[Chunk]: ${chunkText}`,
        );
      } else {
        contextualizedInputs.push(`search_document: ${chunkText}`);
      }
    }

    const chunkEmbeddings = await this.embedBatch(contextualizedInputs);

    const results: ChunkEmbedding[] = [];
    boundaries.forEach(([start, end], i) => {
      const chunkEmbedding = chunkEmbeddings[i];
      const ctxLen = contextWindows[i];
      const blended = chunkEmbedding.map(
        (v, j) => 0.8 * v + 0.2 * docEmbedding[j],
      );
      const normalized = normalize(blended);
      results.push({
        text: text.slice(start, end),
        embedding: normalized,
        start_char: start,
        end_char: end,
        doc_id: docId,
        metadata: { ...metadata, context_window_chars: ctxLen },
        token_count: Math.max(1, Math.floor((end - start) / 4)),
      });
    });
    return results;
  }
}
