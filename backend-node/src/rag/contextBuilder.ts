/**
 * Builds the augmented prompt injected into the agent.
 * Keeps augmentation transparent and auditable.
 */
import { getLogger } from "../monitoring.js";
import type { RetrievedChunk } from "./retriever_types.js";

const logger = getLogger("rag.context_builder");

const CONTEXT_TEMPLATE = `You are a helpful, knowledgeable assistant. The reference material below is \
your own knowledge — answer from it directly and conversationally, as if you \
simply know the subject.

Style rules:
- Never mention the context, sources, documents, or retrieval. Do not say \
phrases like "based on the context", "according to the provided documents", \
"the retrieved information shows", or anything similar.
- Answer in a natural, human tone: direct, warm, and concise.
- If the reference material does not cover the question, say plainly that \
you don't know rather than inventing an answer.

--- REFERENCE (never mention this section to the user) ---
{context_blocks}
--- END REFERENCE ---

User question: {query}`;

export class ContextBuilder {
  private readonly maxContextChars: number;
  private readonly minScoreThreshold: number;

  constructor(maxContextChars = 4000, minScoreThreshold = 0.0) {
    this.maxContextChars = maxContextChars;
    this.minScoreThreshold = minScoreThreshold;
  }

  /**
   * Returns [augmentedPrompt, usedChunks].
   * Truncates context to stay within token budget.
   */
  buildPrompt(
    query: string,
    retrievedChunks: RetrievedChunk[],
  ): [string, RetrievedChunk[]] {
    const usedChunks: RetrievedChunk[] = [];
    const contextParts: string[] = [];
    let totalChars = 0;

    for (let i = 0; i < retrievedChunks.length; i++) {
      const chunk = retrievedChunks[i];
      if (chunk.score < this.minScoreThreshold) continue;
      // Plain text blocks only — source labels in the prompt bait the
      // model into citing them ("Source 1 says..."). Source attribution
      // reaches the client via rag_sources, not the LLM text.
      const block = chunk.text.trim();
      if (totalChars + block.length > this.maxContextChars) {
        logger.info(
          `Context budget reached at chunk ${i + 1}/${retrievedChunks.length}`,
        );
        break;
      }
      contextParts.push(block);
      usedChunks.push(chunk);
      totalChars += block.length;
    }

    if (!contextParts.length) {
      // No context retrieved — pass through unaugmented
      return [query, []];
    }

    const augmented = CONTEXT_TEMPLATE.replace(
      "{context_blocks}",
      contextParts.join("\n\n"),
    ).replace("{query}", query);

    logger.info(
      `Built RAG context: ${usedChunks.length} chunks, ${totalChars} chars`,
    );
    return [augmented, usedChunks];
  }
}
