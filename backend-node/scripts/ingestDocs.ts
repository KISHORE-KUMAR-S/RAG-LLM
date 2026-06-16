/**
 * Bulk-ingest every .txt / .pdf under ./documents into the LanceDB store.
 * Run offline: `npm run ingest`.
 *
 * PDF text is extracted with pdf-parse. The Python version also reconstructs
 * tables via pdfplumber; that layout work is omitted here — plain page text
 * is ingested instead.
 */
import { readdir, readFile, stat } from "node:fs/promises";
import path from "node:path";

import { LateChunkingEmbedder } from "../src/rag/embedder.js";
import { LanceRetriever } from "../src/rag/retriever.js";
import { DocumentIngestionPipeline } from "../src/rag/ingestion.js";
import { getSettings } from "../src/config.js";

function cleanLayoutText(text: string): string {
  // Collapse padding space-runs that mimic page layout; left as-is they
  // become near-empty chunks that pollute retrieval.
  text = text.replace(/[ \t]{2,}/g, " ");
  text = text
    .split("\n")
    .map((l) => l.replace(/\s+$/, ""))
    .join("\n");
  return text.replace(/\n{3,}/g, "\n\n");
}

async function extractText(file: string): Promise<string> {
  if (path.extname(file).toLowerCase() !== ".pdf") {
    return readFile(file, "utf-8");
  }
  // Lazy import so the dependency is only needed when ingesting PDFs.
  // pdf-parse ships no type declarations; cast the dynamic import.
  const mod = (await import("pdf-parse")) as unknown as {
    default: (b: Buffer) => Promise<{ text: string }>;
  };
  const pdfParse = mod.default;
  const buf = await readFile(file);
  const data = await pdfParse(buf);
  return cleanLayoutText(data.text.trim());
}

async function walk(dir: string): Promise<string[]> {
  const out: string[] = [];
  for (const entry of await readdir(dir)) {
    const full = path.join(dir, entry);
    if ((await stat(full)).isDirectory()) {
      out.push(...(await walk(full)));
    } else if (/\.(pdf|txt)$/i.test(entry)) {
      out.push(full);
    }
  }
  return out;
}

async function main(): Promise<void> {
  const settings = getSettings();

  const embedder = new LateChunkingEmbedder({
    ollamaBaseUrl: settings.ragOllamaUrl,
    modelName: settings.ragEmbedModel,
  });
  const retriever = new LanceRetriever({ dbPath: settings.ragDbPath, embedder });
  await retriever.connect();

  const pipeline = new DocumentIngestionPipeline({ retriever, embedder });

  const docsDir = "documents";
  try {
    await stat(docsDir);
  } catch {
    console.log(`[WARN] '${docsDir}' folder not found — create it and add .txt or .pdf files`);
    retriever.close();
    return;
  }

  const paths = (await walk(docsDir)).sort();
  for (const file of paths) {
    const text = await extractText(file);
    const result = await pipeline.ingestText(text, path.parse(file).name, {
      source_file: file,
    });
    const status = result.success ? "OK" : "FAIL";
    console.log(
      `[${status}] ${result.doc_id}: ${result.chunks_indexed} chunks ` +
        `(${result.elapsed_seconds.toFixed(2)}s)`,
    );
    if (result.errors.length) console.log(`  errors: ${result.errors}`);
  }

  retriever.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
