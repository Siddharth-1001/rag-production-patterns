"""Recursive character-based chunking strategy.

Splits text by trying a hierarchy of separators in order:
  1. Double newline (paragraph boundary)
  2. Single newline (line boundary)
  3. Period + space (sentence boundary)
  4. Space (word boundary)
  5. Empty string (character-level fallback)

This mirrors LangChain's RecursiveCharacterTextSplitter but is implemented
from scratch so it has no LangChain dependency and its behaviour is fully
documented and testable.

Primary failure mode: code blocks get split at the wrong delimiter
(e.g. split on ``\\n`` inside a code listing that uses ``\\n\\n`` as a
semantic unit). See failure_catalog/003_recursive_code_split.md.
"""

from typing import Any

from src.base import BaseChunker, Chunk

_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker(BaseChunker):
    """Splits text recursively through a separator hierarchy.

    Args:
        chunk_size: Target maximum character count per chunk.
        overlap: Number of characters to repeat across consecutive chunks.
        separators: Ordered list of separator strings to try. The first
            separator that produces splits is used; if a split is still too
            large, the next separator is tried recursively.
        metadata: Extra key-value pairs merged into every chunk's metadata.

    Raises:
        ValueError: If ``chunk_size`` <= 0 or ``overlap`` >= ``chunk_size``.

    Example::

        chunker = RecursiveChunker(chunk_size=1000, overlap=100)
        chunks = chunker.chunk(text, doc_id="readme")
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 100,
        separators: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be < chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators if separators is not None else _DEFAULT_SEPARATORS
        self._extra_metadata: dict[str, Any] = metadata or {}

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        """Split *text* recursively using the configured separator hierarchy.

        Args:
            text: Full document text. Returns empty list for blank input.
            doc_id: Identifier attached to every chunk.

        Returns:
            Ordered list of :class:`~src.base.Chunk` objects.
        """
        if not text or not text.strip():
            return []

        raw_splits = self._split_text(text, self.separators)
        merged = self._merge_splits(raw_splits, self.chunk_size, self.overlap)

        chunks: list[Chunk] = []
        for i, (split_text, start_char) in enumerate(merged):
            chunks.append(
                Chunk(
                    text=split_text,
                    doc_id=doc_id,
                    chunk_index=i,
                    start_char=start_char,
                    end_char=start_char + len(split_text),
                    metadata={
                        "strategy": "recursive",
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                        **self._extra_metadata,
                    },
                )
            )
        return chunks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_text(self, text: str, separators: list[str]) -> list[tuple[str, int]]:
        """Recursively split *text* into ``(fragment, start_char)`` pairs.

        Args:
            text: Text to split.
            separators: Remaining separator hierarchy to try.

        Returns:
            List of ``(fragment_text, offset_in_original_text)`` tuples.
        """
        if not separators:
            # Character-level fallback — yield individual characters
            return [(ch, i) for i, ch in enumerate(text)]

        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            return [(ch, i) for i, ch in enumerate(text)]

        if sep not in text:
            return self._split_text(text, remaining)

        # Split on *sep*, but track offsets relative to the *text* argument.
        # We need offsets in the *original* full document so callers must
        # pass an adjusted base; here we return offsets local to *text* and
        # the public .chunk() method resolves them via _merge_splits.
        raw_parts: list[tuple[str, int]] = []
        cursor = 0
        for part in text.split(sep):
            raw_parts.append((part, cursor))
            cursor += len(part) + len(sep)

        # If any part is still too large, recurse with the next separator.
        result: list[tuple[str, int]] = []
        for part, offset in raw_parts:
            if len(part) > self.chunk_size and remaining:
                sub = self._split_text(part, remaining)
                result.extend((s, offset + o) for s, o in sub)
            else:
                result.append((part, offset))

        return result

    def _merge_splits(
        self,
        splits: list[tuple[str, int]],
        chunk_size: int,
        overlap: int,
    ) -> list[tuple[str, int]]:
        """Merge small fragments into chunks respecting *chunk_size* and *overlap*.

        Args:
            splits: Ordered ``(fragment, start_char)`` pairs.
            chunk_size: Maximum character count per merged chunk.
            overlap: Characters to carry forward from the previous chunk.

        Returns:
            List of ``(chunk_text, start_char)`` pairs.
        """
        chunks: list[tuple[str, int]] = []
        current_parts: list[str] = []
        current_start: int = 0
        current_len: int = 0

        for text_frag, offset in splits:
            frag_len = len(text_frag)

            if current_len + frag_len > chunk_size and current_parts:
                merged = "".join(current_parts)
                chunks.append((merged, current_start))

                # Keep the overlap tail for the next chunk
                if overlap > 0:
                    overlap_text = merged[-overlap:]
                    current_parts = [overlap_text]
                    current_len = len(overlap_text)
                    # Start char is adjusted back by overlap length
                    current_start = offset - len(overlap_text)
                else:
                    current_parts = []
                    current_len = 0
                    current_start = offset

            if not current_parts:
                current_start = offset

            if text_frag:  # skip empty fragments from consecutive separators
                current_parts.append(text_frag)
                current_len += frag_len

        if current_parts:
            chunks.append(("".join(current_parts), current_start))

        return chunks
