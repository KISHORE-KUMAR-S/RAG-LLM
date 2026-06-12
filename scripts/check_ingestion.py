# scripts/check_ingestion.py
from collections import defaultdict

from app.rag.embedder import LateChunkingEmbedder
from app.rag.retriever import LanceRetriever
from app.config import get_settings

def main():
    settings  = get_settings()
    embedder  = LateChunkingEmbedder(ollama_base_url=settings.rag_ollama_url)
    retriever = LanceRetriever(db_path=settings.rag_db_path, embedder=embedder)
    retriever.connect()

    total = retriever.count()
    print(f"\nTotal chunks in store: {total}")

    if total == 0:
        print("Store is empty — ingestion may have failed.")
        retriever.close()
        return

    # Chunks per document (to_list avoids the pylance dependency of to_pandas)
    rows = retriever._table.search().limit(total).to_list()
    per_doc: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        per_doc[row["doc_id"]].append(row)

    print(f"\n{'doc_id':<30} {'chunks':>8} {'avg_tokens':>12} {'coverage':>16}")
    print("-" * 70)
    for doc_id in sorted(per_doc):
        chunks = per_doc[doc_id]
        avg_tokens = sum(c["token_count"] for c in chunks) / len(chunks)
        first = min(c["start_char"] for c in chunks)
        last = max(c["end_char"] for c in chunks)
        print(
            f"{doc_id:<30} "
            f"{len(chunks):>8} "
            f"{avg_tokens:>12.1f} "
            f"{first}-{last} chars"
        )

    retriever.close()

if __name__ == "__main__":
    main()
