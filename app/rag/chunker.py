"""
Semantic chunker: find natural boundaries rather than fixed token counts.
Applied AFTER embedding (hence 'late' chunking philosophy).
"""

from __future__ import annotations
import re
from dataclasses import dataclass

@dataclass
class ChunkBoundary:
    start: int
    end: int
    boundary_type: str # "paragraph", "sentence", "semantic_shift"

class SemanticChunker:
    """
    Identifies chunk boundaries using structural and semantic signals.
    Boundaries are detected on the raw text; embeddings happen after.
    """

    def __init__(
        self,
        min_chunk_chars: int = 200,
        max_chunk_chars: int = 1500,
        overlap_chars: int = 100
    ):
        self.min_chunk = min_chunk_chars
        self.max_chunk = max_chunk_chars
        self.overlap = overlap_chars

        # Priority-ordered boundary patterns
        self._paragraph_pattern = re.compile(r"\n\s*\n")
        self._section_pattern = re.compile(r"\n#{1,3}\s+")  # Markdown headers
        self._sentence_endings = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    
    def find_boundaries(self, text: str) -> list[tuple[int, int]]:
        """
        Returns (start, end) char pairs for each chunk.
        Uses paragraph > section > sentence priority for splitting.
        Enforces min/max bounds, adds overlap for retrieval continuity.
        """

        # Finds all natural break points
        breaks = self._find_natural_breaks(text)

        # Convert breaks to (start, end) spans respecting size constraints
        spans = self._breaks_to_spans(text, breaks)

        # Add overlap between adjacent chunks
        return self._add_overlap(text, spans)
    
    def _find_natural_breaks(self, text: str) -> list[int]:
        breaks = set()

        for match in self._section_pattern.finditer(text):
            breaks.add(match.start())
        
        for match in self._paragraph_pattern.finditer(text):
            breaks.add(match.start())
        
        for match in self._sentence_endings.finditer(text):
            breaks.add(match.start())

        return sorted(breaks)
    
    def _breaks_to_spans(self, text: str, breaks: list[int]):
        spans = []
        start = 0
        total = len(text)

        for brk in breaks:
            if brk - start < self.min_chunk:
                continue # Too small - keep accumulating
            if brk - start > self.max_chunk:
                # Force-split at max_chunk boundary
                for forced in range(start + self.max_chunk, brk, self.max_chunk):
                    spans.append((start, min(forced, total)))
                    start = min(forced, total)
            spans.append((start, brk))
            start = brk
        
        if start < total:
            spans.append((start, total))
        
        return spans
    
    def _add_overlap(
            self, text: str, spans: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        if not spans or self.overlap == 0:
            return spans

        overlapped = []
        for i, (start, end) in enumerate(spans):
            if i > 0:
                # Pull back start by overlap amount
                new_start = max(0, start - self.overlap)
                # Snap to word boundary
                while new_start > 0 and text[new_start] not in " \n":
                    new_start -= 1
                overlapped.append((new_start, end))
            else:
                overlapped.append((start, end))
        return overlapped