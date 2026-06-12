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
    token_count: int = 0  # estimated; stored in LanceDB for budget queries

class LateChunkingEmbedder:
    """
    Implements late-chunking: embed the full document at token level,
    then pool embeddings over chunk spans. Each chunk embedding retains
    cross-document context that naive per-chunk embedding loses.
    """

    def __init__(
        self, 
        model_name: str = "nomic-embed-text",
        ollama_base_url: str = "http://localhost:11434",
        max_doc_tokens: int = 2048,
    ):
        self.model_name = model_name
        self.base_url = ollama_base_url
        self.max_doc_tokens = max_doc_tokens
    
    def _truncate(self, text: str) -> str:
        max_chars = self.max_doc_tokens * 4
        return text[:max_chars]

    def _embed_single(self, text: str) -> np.ndarray:
        # Must use /api/embed: it returns L2-normalized vectors. The legacy
        # /api/embeddings endpoint returns unnormalized vectors (norm ~20),
        # which would dominate the 0.8/0.2 blend below.
        response = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model_name, "input": [self._truncate(text)]},
            timeout=60
        )
        response.raise_for_status()
        return np.array(response.json()["embeddings"][0], dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a retrieval query. Normalized to match stored chunk vectors."""
        # nomic-embed-text is trained with task prefixes; query and document
        # prefixes must pair up or retrieval quality degrades.
        vec = self._embed_single(f"search_query: {query}")
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _embed_batch(self, texts: list[str], batch_size: int = 64) -> list[np.ndarray]:
        # Ollama /api/embed returns 400 for empty inputs and can choke on
        # very large payloads — keep inputs non-empty and split into batches.
        truncated = [self._truncate(t) for t in texts]
        results: list[np.ndarray] = []
        for i in range(0, len(truncated), batch_size):
            response = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model_name, "input": truncated[i:i + batch_size]},
                timeout=300
            )
            response.raise_for_status()
            results.extend(
                np.array(e, dtype=np.float32)
                for e in response.json()["embeddings"]
            )
        return results

    def embed_document_with_chunks(
            self,
            text: str,
            chunk_boundaries: list[tuple[int, int]],
            doc_id: str,
            metadata: Optional[dict] = None
    ) -> list[ChunkEmbedding]:
        metadata = metadata or {}
        doc_embedding = self._embed_single(f"search_document: {text}")

        # Empty/whitespace chunks would 400 the embed API and carry no signal
        chunk_boundaries = [
            (s, e) for s, e in chunk_boundaries if text[s:e].strip()
        ]

        contextualized_inputs: list[str] = []
        context_windows: list[int] = []
        for start, end in chunk_boundaries:
            chunk_text = text[start:end]
            context_start = max(0, start - 512)
            context_prefix = text[context_start:start].strip()
            context_windows.append(len(context_prefix))
            if context_prefix:
                contextualized_inputs.append(
                    f"search_document: [Context]: {context_prefix}\n\n[Chunk]: {chunk_text}"
                )
            else:
                contextualized_inputs.append(f"search_document: {chunk_text}")

        chunk_embeddings = self._embed_batch(contextualized_inputs)

        results: list[ChunkEmbedding] = []
        for (start, end), chunk_embedding, ctx_len in zip(
            chunk_boundaries, chunk_embeddings, context_windows
        ):
            blended = 0.8 * chunk_embedding + 0.2 * doc_embedding
            norm = np.linalg.norm(blended)
            if norm > 0:
                blended = blended / norm
            results.append(ChunkEmbedding(
                text=text[start:end],
                embedding=blended.tolist(),
                start_char=start,
                end_char=end,
                doc_id=doc_id,
                metadata={**metadata, "context_window_chars": ctx_len},
                token_count=max(1, (end - start) // 4),
            ))
        return results