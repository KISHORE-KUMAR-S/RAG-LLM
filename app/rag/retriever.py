"""
Retriever: manages the vector store and performs hybrid retrieval.
Built for ChromaDB (swap for Qdrant/Weaviate in production).
Add 'chromadb' to pyproject.toml dependencies.
"""
from __future__ import annotations
import hashlib
import math
from collections import defaultdict
import re
from typing import Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.monitoring import get_logger
from app.rag.embedder import LateChunkingEmbedder, ChunkEmbedding

logger = get_logger("rag.retriever")

class HybridRetriever:
    """
    Combines dense vector search with sparse BM25-style keyword matching.
    Reciprocal Rank Fusion merges both result lists.

    Production note: replace in-memory BM25 with Elasticsearch/OpenSearch
    or Qdrant's built-in sparse vector support.
    """

    def __init__(
        self,
        collection_name: str = "enterprise_docs",
        embedder: Optional[LateChunkingEmbedder] = None,
        top_k: int = 5,
        vector_weight: float = 0.7,  # weight for dense vs sparse
        persist_directory: str = "./chroma_db",
    ):
        self.top_k = top_k
        self.vector_weight = vector_weight
        self.sparse_weight = 1.0 - vector_weight
        self.embedder = embedder or LateChunkingEmbedder()

        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Simple in-memory inverted index for BM25 approximation
        self._inverted_index: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self._doc_lengths: dict[str, int] = {}
        self._avg_doc_length: float = 0.0
        self._k1, self._b = 1.5, 0.75  # BM25 tuning params

    def add_chunks(self, chunks: list[ChunkEmbedding]) -> None:
        """Upsert chunks into vector store and update BM25 index."""
        if not chunks:
            return

        ids, embeddings, documents, metadatas = [], [], [], []

        for chunk in chunks:
            chunk_id = hashlib.md5(
                f"{chunk.doc_id}:{chunk.start_char}:{chunk.end_char}".encode()
            ).hexdigest()

            ids.append(chunk_id)
            embeddings.append(chunk.embedding)
            documents.append(chunk.text)
            metadatas.append({
                **chunk.metadata,
                "doc_id": chunk.doc_id,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            })

            # Update BM25 index
            self._index_for_bm25(chunk_id, chunk.text)

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"Indexed {len(chunks)} chunks into vector store")

    def retrieve(
        self,
        query: str,
        filters: Optional[dict] = None,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Hybrid retrieval: dense + sparse → RRF fusion.
        Returns ranked list of {text, score, metadata} dicts.
        """
        k = top_k or self.top_k

        # Dense retrieval
        query_embedding = self.embedder._get_token_embeddings(query).tolist()
        dense_results = self._dense_search(query_embedding, k * 2, filters)

        # Sparse retrieval (BM25 approximation)
        sparse_results = self._sparse_search(query, k * 2)

        # Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(
            dense_results, sparse_results, k=k
        )

        return fused[:k]

    def _dense_search(
        self,
        query_embedding: list[float],
        n: int,
        filters: Optional[dict],
    ) -> list[dict]:
        where = filters or None
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n, self._collection.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "metadata": meta,
                "score": 1.0 - dist,  # cosine distance → similarity
            })
        return output

    def _sparse_search(self, query: str, n: int) -> list[dict]:
        tokens = self._tokenize(query)
        scores: dict[str, float] = defaultdict(float)

        for token in tokens:
            for chunk_id, tf in self._inverted_index.get(token, []):
                dl = self._doc_lengths.get(chunk_id, 1)
                idf = math.log(
                    (self._collection.count() + 1)
                    / (len(self._inverted_index.get(token, [])) + 1)
                )
                bm25 = idf * (tf * (self._k1 + 1)) / (
                    tf + self._k1 * (1 - self._b + self._b * dl / max(self._avg_doc_length, 1))
                )
                scores[chunk_id] += bm25

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]

        # Fetch documents for top sparse results
        if not ranked:
            return []

        results = self._collection.get(
            ids=[r[0] for r in ranked],
            include=["documents", "metadatas"],
        )
        return [
            {
                "text": doc,
                "metadata": meta,
                "score": scores[chunk_id],
            }
            for chunk_id, doc, meta in zip(
                [r[0] for r in ranked],
                results["documents"],
                results["metadatas"],
            )
        ]

    def _reciprocal_rank_fusion(
        self,
        dense: list[dict],
        sparse: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """RRF: score = Σ weight / (rank + k)"""
        rrf_scores: dict[str, float] = defaultdict(float)
        doc_store: dict[str, dict] = {}

        for rank, result in enumerate(dense):
            key = result["text"][:100]  # Use text prefix as dedup key
            rrf_scores[key] += self.vector_weight / (rank + k)
            doc_store[key] = result

        for rank, result in enumerate(sparse):
            key = result["text"][:100]
            rrf_scores[key] += self.sparse_weight / (rank + k)
            doc_store[key] = result

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {**doc_store[key], "rrf_score": score}
            for key, score in fused
        ]

    def _index_for_bm25(self, chunk_id: str, text: str) -> None:
        tokens = self._tokenize(text)
        tf_counts: dict[str, int] = defaultdict(int)
        for token in tokens:
            tf_counts[token] += 1

        self._doc_lengths[chunk_id] = len(tokens)
        total = sum(self._doc_lengths.values())
        self._avg_doc_length = total / len(self._doc_lengths)

        for token, count in tf_counts.items():
            tf = count / len(tokens)
            existing = [e for e in self._inverted_index[token] if e[0] != chunk_id]
            self._inverted_index[token] = existing + [(chunk_id, tf)]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.sub(r"[^\w\s]", "", text.lower()).split()