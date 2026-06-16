/**
 * scripts/checkIngestion.ts
 * Print a per-document summary of what is currently stored in LanceDB.
 * Run: `npm run check-ingestion`.
 */
import { LateChunkingEmbedder } from "../src/rag/embedder.js";
import { LanceRetriever } from "../src/rag/retriever.js";
import { getSettings } from "../src/config.js";

interface Row {
  doc_id: string;
  token_count: number;
  start_char: number;
  end_char: number;
}

async function main(): Promise<void> {
  const settings = getSettings();
  const embedder = new LateChunkingEmbedder({ ollamaBaseUrl: settings.ragOllamaUrl });
  const retriever = new LanceRetriever({ dbPath: settings.ragDbPath, embedder });
  await retriever.connect();

  const total = await retriever.count();
  console.log(`\nTotal chunks in store: ${total}`);

  if (total === 0) {
    console.log("Store is empty — ingestion may have failed.");
    retriever.close();
    return;
  }

  const rows = (await retriever.rawTable
    .query()
    .limit(total)
    .toArray()) as unknown as Row[];

  const perDoc = new Map<string, Row[]>();
  for (const row of rows) {
    const list = perDoc.get(row.doc_id) ?? [];
    list.push(row);
    perDoc.set(row.doc_id, list);
  }

  console.log(
    `\n${"doc_id".padEnd(30)} ${"chunks".padStart(8)} ` +
      `${"avg_tokens".padStart(12)} ${"coverage".padStart(16)}`,
  );
  console.log("-".repeat(70));
  for (const docId of [...perDoc.keys()].sort()) {
    const chunks = perDoc.get(docId)!;
    const avgTokens =
      chunks.reduce((a, c) => a + c.token_count, 0) / chunks.length;
    const first = Math.min(...chunks.map((c) => c.start_char));
    const last = Math.max(...chunks.map((c) => c.end_char));
    console.log(
      `${docId.padEnd(30)} ${String(chunks.length).padStart(8)} ` +
        `${avgTokens.toFixed(1).padStart(12)} ${`${first}-${last} chars`.padStart(16)}`,
    );
  }

  retriever.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
