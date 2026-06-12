import re
from pathlib import Path
import pdfplumber
from app.rag.embedder import LateChunkingEmbedder
from app.rag.retriever import LanceRetriever
from app.rag.ingestion import DocumentIngestionPipeline
from app.config import get_settings

def _table_to_markdown(table: list[list[str | None]]) -> str:
    rows = [["" if c is None else c for c in row] for row in table]
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    return f"{header}\n{sep}\n{body}"

def _clean_layout_text(text: str) -> str:
    # extract_text(layout=True) pads lines with space runs to mimic the page
    # layout; left as-is they become near-empty chunks that pollute retrieval.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text)

def extract_text(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8")
    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = _clean_layout_text((page.extract_text(layout=True) or "").strip())
            tables = page.extract_tables()
            if tables:
                parts.append(text)
                for t in tables:
                    parts.append(_table_to_markdown(t))
            else:
                parts.append(text)
    return "\n\n".join(parts)

def main():
    settings = get_settings()

    embedder = LateChunkingEmbedder(
        ollama_base_url=settings.rag_ollama_url,
        model_name=settings.rag_embed_model,
    )
    retriever = LanceRetriever(
        db_path=settings.rag_db_path,
        embedder=embedder,
    )
    retriever.connect()

    pipeline = DocumentIngestionPipeline(retriever=retriever, embedder=embedder)

    docs_dir = Path("documents")
    if not docs_dir.exists():
        print(f"[WARN] '{docs_dir}' folder not found — create it and add .txt or .pdf files")
        retriever.close()
        return

    paths = sorted([*docs_dir.glob("**/*.pdf"), *docs_dir.glob("**/*.txt")])
    for path in paths:
        text = extract_text(path)
        result = pipeline.ingest_text(
            text,
            doc_id=path.stem,
            metadata={"source_file": str(path)},
        )
        status = "OK" if result.success else "FAIL"
        print(f"[{status}] {result.doc_id}: {result.chunks_indexed} chunks ({result.elapsed_seconds:.2f}s)")
        if result.errors:
            print(f"  errors: {result.errors}")

    retriever.close()

if __name__ == "__main__":
    main()