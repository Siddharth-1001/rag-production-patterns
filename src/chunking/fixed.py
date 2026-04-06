"""Fixed-size chunking strategy.

Splits text into non-overlapping (or overlapping) token-counted windows.
This is the simplest strategy and the one most tutorials show — but it has a
well-documented failure mode: it severs semantic units mid-sentence.

See failure_catalog/001_chunk_boundary_hallucination.md for the root cause.
"""

import re
from typing import Any

import tiktoken

from src.base import BaseChunker, Chunk


class FixedChunker(BaseChunker):
    """Splits text into fixed-size token windows with optional overlap.

    Uses ``tiktoken`` to count tokens so that chunk sizes are consistent
    regardless of whitespace or Unicode variation.

    Args:
        chunk_size: Maximum number of tokens per chunk. Must be > 0.
        overlap: Number of tokens from the end of one chunk to repeat at the
            start of the next. Must be >= 0 and < chunk_size.
        encoding_name: tiktoken encoding used for tokenisation.
            Defaults to ``"cl100k_base"`` (GPT-4 / text-embedding-3-*).
        metadata: Extra key-value pairs merged into every produced chunk's
            ``metadata`` dict.

    Raises:
        ValueError: If ``chunk_size`` <= 0 or ``overlap`` >= ``chunk_size``.

    Example::

        chunker = FixedChunker(chunk_size=512, overlap=64)
        chunks = chunker.chunk("Long document text...", doc_id="doc-001")
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        encoding_name: str = "cl100k_base",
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
        self.encoding = tiktoken.get_encoding(encoding_name)
        self._extra_metadata: dict[str, Any] = metadata or {}

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        """Split *text* into fixed-size token windows.

        Args:
            text: Full document text. Returns empty list for blank input.
            doc_id: Identifier attached to every chunk.

        Returns:
            Ordered list of :class:`~src.base.Chunk` objects. Each chunk's
            ``start_char`` / ``end_char`` point back into the original *text*.
        """
        if not text or not text.strip():
            return []

        tokens = self.encoding.encode(text)
        if not tokens:
            return []

        # Build a character-offset lookup: token_index -> (start_char, end_char)
        char_offsets = _build_char_offsets(text, tokens, self.encoding)

        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        chunk_index = 0

        for start_tok in range(0, len(tokens), step):
            end_tok = min(start_tok + self.chunk_size, len(tokens))
            window_tokens = tokens[start_tok:end_tok]

            chunk_text = self.encoding.decode(window_tokens)
            start_char = char_offsets[start_tok][0]
            end_char = char_offsets[end_tok - 1][1]

            chunks.append(
                Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    start_char=start_char,
                    end_char=end_char,
                    metadata={
                        "strategy": "fixed",
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                        **self._extra_metadata,
                    },
                )
            )
            chunk_index += 1

            if end_tok == len(tokens):
                break

        return chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_char_offsets(
    text: str,
    tokens: list[int],
    encoding: tiktoken.Encoding,
) -> list[tuple[int, int]]:
    """Return a list of (start_char, end_char) for each token in *tokens*.

    Tiktoken does not expose per-token character offsets directly, so we
    reconstruct them by decoding individual tokens and scanning forward through
    the original text.

    Args:
        text: The original document text.
        tokens: Token IDs produced by *encoding* for *text*.
        encoding: The tiktoken encoding instance.

    Returns:
        A list of ``(start_char, end_char)`` tuples, one per token.
    """
    offsets: list[tuple[int, int]] = []
    cursor = 0

    for token_id in tokens:
        token_str = encoding.decode([token_id])
        # Tokens may start with a space that was normalised; find the next
        # occurrence starting from cursor.
        idx = text.find(token_str, cursor)
        if idx == -1:
            # Fallback: keep cursor position (handles rare BPE edge cases)
            offsets.append((cursor, cursor + len(token_str)))
        else:
            offsets.append((idx, idx + len(token_str)))
            cursor = idx + len(token_str)

    return offsets
