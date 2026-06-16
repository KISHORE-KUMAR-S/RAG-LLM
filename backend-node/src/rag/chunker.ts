/**
 * Semantic chunker: find natural boundaries rather than fixed token counts.
 * Applied AFTER embedding (hence 'late' chunking philosophy).
 */

export interface ChunkBoundary {
  start: number;
  end: number;
  boundary_type: string; // "paragraph", "sentence", "semantic_shift"
}

/**
 * Identifies chunk boundaries using structural and semantic signals.
 * Boundaries are detected on the raw text; embeddings happen after.
 */
export class SemanticChunker {
  private readonly minChunk: number;
  private readonly maxChunk: number;
  private readonly overlap: number;

  // Priority-ordered boundary patterns
  private readonly paragraphPattern = /\n\s*\n/g;
  private readonly sectionPattern = /\n#{1,3}\s+/g; // Markdown headers
  private readonly sentenceEndings = /(?<=[.!?])\s+(?=[A-Z])/g;

  constructor(minChunkChars = 200, maxChunkChars = 1500, overlapChars = 100) {
    this.minChunk = minChunkChars;
    this.maxChunk = maxChunkChars;
    this.overlap = overlapChars;
  }

  /**
   * Returns [start, end] char pairs for each chunk.
   * Uses paragraph > section > sentence priority for splitting.
   * Enforces min/max bounds, adds overlap for retrieval continuity.
   */
  findBoundaries(text: string): [number, number][] {
    const breaks = this.findNaturalBreaks(text);
    const spans = this.breaksToSpans(text, breaks);
    return this.addOverlap(text, spans);
  }

  private findNaturalBreaks(text: string): number[] {
    const breaks = new Set<number>();
    for (const m of text.matchAll(this.sectionPattern)) breaks.add(m.index!);
    for (const m of text.matchAll(this.paragraphPattern)) breaks.add(m.index!);
    for (const m of text.matchAll(this.sentenceEndings)) breaks.add(m.index!);
    return [...breaks].sort((a, b) => a - b);
  }

  private breaksToSpans(text: string, breaks: number[]): [number, number][] {
    const spans: [number, number][] = [];
    let start = 0;
    const total = text.length;

    for (const brk of breaks) {
      if (brk - start < this.minChunk) continue; // too small — keep accumulating
      if (brk - start > this.maxChunk) {
        // Force-split at max_chunk boundary
        for (
          let forced = start + this.maxChunk;
          forced < brk;
          forced += this.maxChunk
        ) {
          const stop = Math.min(forced, total);
          spans.push([start, stop]);
          start = stop;
        }
      }
      spans.push([start, brk]);
      start = brk;
    }

    if (start < total) spans.push([start, total]);
    return spans;
  }

  private addOverlap(
    text: string,
    spans: [number, number][],
  ): [number, number][] {
    if (!spans.length || this.overlap === 0) return spans;

    const overlapped: [number, number][] = [];
    spans.forEach(([start, end], i) => {
      if (i > 0) {
        let newStart = Math.max(0, start - this.overlap);
        // Snap to word boundary
        while (newStart > 0 && ![" ", "\n"].includes(text[newStart])) {
          newStart -= 1;
        }
        overlapped.push([newStart, end]);
      } else {
        overlapped.push([start, end]);
      }
    });
    return overlapped;
  }
}
