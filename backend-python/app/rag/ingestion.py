"""
Ingestion pipeline: document → chunks → late-chunk embeddings → vector store.
Run this offline or as a background task; never in the request path.
"""
from __future__ import annotations
import uuid
import time
from dataclasses import dataclass
from pathlib import Path
from app.rag.chunker import SemanticChunker
from app.rag.embedder import LateChunkingEmbedder
from app.rag.retriever import LanceRetriever as HybridRetriever
from app.monitoring import get_logger

logger = get_logger("rag.ingestion")


@dataclass
class IngestionResult:
    doc_id: str
    chunks_indexed: int
    elapsed_seconds: float
    success: bool = True
    errors: list[str] | None = None

class DocumentIngestionPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        chunker: SemanticChunker | None = None,
        embedder: LateChunkingEmbedder | None = None
    ):
        self.retriever = retriever
        self.chunker = chunker or SemanticChunker()
        self.embedder = embedder or LateChunkingEmbedder()

    def ingest_text(
        self, 
        text: str,
        doc_id: str | None = None,
        metadata: dict | None = None,
    ) -> IngestionResult:
        """Returns ingestion result with metadata."""
        doc_id = doc_id or str(uuid.uuid4())
        metadata = metadata or {}
        errors: list[str] = []
        start = time.perf_counter()

        try:
            boundaries = self.chunker.find_boundaries(text)
            logger.info(f"Found {len(boundaries)} chunk boundaries for doc {doc_id}")

            chunks = self.embedder.embed_document_with_chunks(
                text=text,
                chunk_boundaries=boundaries,
                doc_id=doc_id,
                metadata=metadata
            )

            self.retriever.add_chunks(chunks=chunks)
            return IngestionResult(
                doc_id=doc_id,
                chunks_indexed=len(chunks),
                elapsed_seconds=time.perf_counter() - start,
                success=True,
                errors=errors,
            )
        except Exception as e:
            errors.append(str(e))
            return IngestionResult(
                doc_id=doc_id,
                chunks_indexed=0,
                elapsed_seconds=time.perf_counter() - start,
                success=False,
                errors=errors,
            )

    def ingest_file(self, path: str | Path, metadata: dict | None = None) -> IngestionResult:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        return self.ingest_text(
            text,
            doc_id=path.stem,
            metadata={"source_file": str(path), **(metadata or {})},
        )

    def ingest_directory(
        self, directory: str | Path, glob: str = "**/*.txt"
    ) -> list[IngestionResult]:
        directory = Path(directory)
        paths = sorted(directory.glob(glob))
        results: list[IngestionResult] = []
        for path in paths:
            result = self.ingest_file(path)
            results.append(result)
        return results