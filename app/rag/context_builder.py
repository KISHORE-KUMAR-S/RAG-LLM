"""
Builds the augmented prompt injected into the agent.
Keeps augmentation transparent and auditable.
"""
from __future__ import annotations
from app.monitoring import get_logger
from app.rag.retriever import RetrievedChunk

logger = get_logger("rag.context_builder")

CONTEXT_TEMPLATE = """\
You are a helpful, knowledgeable assistant. The reference material below is \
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

User question: {query}"""


class ContextBuilder:

    def __init__(self, max_context_chars: int = 4000, min_score_threshold: float = 0.0):
        self.max_context_chars = max_context_chars
        self.min_score_threshold = min_score_threshold

    def build_prompt(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[str, list[RetrievedChunk]]:
        """
        Returns (augmented_prompt, used_chunks).
        Truncates context to stay within token budget.
        """
        used_chunks = []
        context_parts = []
        total_chars = 0

        for i, chunk in enumerate(retrieved_chunks):
            if chunk.score < self.min_score_threshold:
                continue
            # Plain text blocks only — source labels in the prompt bait the
            # model into citing them ("Source 1 says..."). Source attribution
            # reaches the client via rag_sources, not the LLM text.
            block = chunk.text.strip()
            if total_chars + len(block) > self.max_context_chars:
                logger.info(
                    f"Context budget reached at chunk {i+1}/{len(retrieved_chunks)}"
                )
                break

            context_parts.append(block)
            used_chunks.append(chunk)
            total_chars += len(block)

        if not context_parts:
            # No context retrieved — pass through unaugmented
            return query, []

        context_blocks = "\n\n".join(context_parts)
        augmented = CONTEXT_TEMPLATE.format(
            context_blocks=context_blocks,
            query=query,
        )
        logger.info(
            f"Built RAG context: {len(used_chunks)} chunks, "
            f"{total_chars} chars"
        )
        return augmented, used_chunks