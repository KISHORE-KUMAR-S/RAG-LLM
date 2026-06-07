"""
Builds the augmented prompt injected into the agent.
Keeps augmentation transparent and auditable.
"""
from __future__ import annotations
from app.monitoring import get_logger

logger = get_logger("rag.context_builder")

CONTEXT_TEMPLATE = """\
You are a helpful assistant with access to the following relevant context \
retrieved from enterprise documentation. Use this context to inform your \
response, but do not fabricate information not present in it.

--- RETRIEVED CONTEXT ---
{context_blocks}
--- END CONTEXT ---

User question: {query}"""


class ContextBuilder:

    def __init__(self, max_context_chars: int = 4000):
        self.max_context_chars = max_context_chars

    def build_prompt(
        self,
        query: str,
        retrieved_chunks: list[dict],
    ) -> tuple[str, list[dict]]:
        """
        Returns (augmented_prompt, used_chunks).
        Truncates context to stay within token budget.
        """
        used_chunks = []
        context_parts = []
        total_chars = 0

        for i, chunk in enumerate(retrieved_chunks):
            block = (
                f"[Source {i+1}] "
                f"(doc: {chunk['metadata'].get('doc_id', 'unknown')}, "
                f"score: {chunk.get('rrf_score', chunk.get('score', 0)):.3f})\n"
                f"{chunk['text'].strip()}"
            )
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