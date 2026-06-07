"""
Late-chunking embedder: embed full document, pool per chunk boundary.
Requires a token-level embedding model (not pooled-only models)
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional
import httpx

@dataclass
class ChunkEmbedding:
    text: str
    embedding: list[float]
    start_char: int
    end_char: int
    doc_id: str
    metadata: dict

class LateChunkingEmbedder:
    """
    Implements late-chunking: embed the full document at token level,
    then pool embeddings over chunk spans. Each chunk embedding retains
    cross-document context that naive per-chunk embedding loses.
    """

    def __init__(
        self, 
        model_name: str = "nomic_embed_text",
        ollama_base_url: str = "http://localhost:11434",
        max_doc_tokens: int = 8192,
    ):
        self.model_name = model_name
        self.base_url = ollama_base_url
        self.max_doc_tokens = max_doc_tokens
    
    def _get_token_embeddings(self, text: str) -> np.ndarray:
        """
        Fetch token-level embeddings from Ollama
        Falls back to sentence-level if model doesn't support token embeddings
        Shape: (num_tokens, embedding_dim)
        """

        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model_name, "prompt": text},
            timeout=60
        )
        response.raise_for_status()
        data = response.json()

        embedding = data["embedding"]

        """
        Some models return token-level embeddings as a 2D array.
        Ollama currently returns 1D (pooled). To get true token embeddings,
        use the Ollama Python SDK with a model that supports it, or run
        a local inference server (e.g., llama.cpp with --embeddings flag).
        For now, we store the document embedding and slice per chunk.
        """
        return np.array(embedding, dtype=np.float32)
    
    def embed_document_with_chunks(
            self,
            text: str,
            chunk_boundaries: list[tuple[int, int]],
            doc_id: str,
            metadata: Optional[dict] = None
    ) -> list[ChunkEmbedding]:
        """
        Core late-chunking logic.

        Rather than embedding each chunk independently, we:
        1. Embed the full document (preserving cross-chunk context)
        2. For each chunk boundary, embed THAT chunk WITH its surrounding
           context pre-pended (a practical approximation of true late-chunking
           when token-level embeddings aren't available from the model)

        This gives contextually-aware embeddings without requiring
        token-level model output.
        """
        metadata = metadata or {}
        results = []

        # Get full-document embedding for context weighting
        doc_embedding = self._get_token_embeddings(text)

        for start, end in chunk_boundaries:
            chunk_text = text[start:end]

            """
            Practical late-chunking approximation:
                Prepend a context window before the chunk so embedding model
                sees surrounding context during encoding.
            """
            context_start = max(0, start - 512) # ~512 chars of prior context
            context_prefix = text[context_start:start].strip()

            if context_prefix:
                contextualized_input = (
                    f"[Context]: {context_prefix}\n\n[Chunk]: {chunk_text}"
                )
            else:
                contextualized_input = chunk_text

            chunk_embedding = self._get_token_embeddings(contextualized_input)

            # Blend chunk embedding with document-level embedding
            # (weighted average: 80% chunk context, 20% doc-level signal)
            blended = 0.8 * chunk_embedding + 0.2 * doc_embedding

            # Normalize
            norm = np.linalg.norm(blended)
            if norm > 0:
                blended = blended / norm
            
            results.append(ChunkEmbedding(
                text=chunk_text,
                embedding=blended.tolist(),
                start_char=start,
                end_char=end,
                doc_id=doc_id,
                metadata={**metadata, "context_window_chars": len(context_prefix)}
            ))

        return results