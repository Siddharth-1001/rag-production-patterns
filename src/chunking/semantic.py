"""Semantic chunking strategy.

Splits text at points where the cosine similarity between consecutive sentence
embeddings drops below a threshold.  Unlike fixed-size or recursive chunkers,
semantic chunking respects topic boundaries rather than character/token counts.

Primary failure mode: over-splits noisy or short text where sentence embeddings
are noisy and every pair looks dissimilar.  See
failure_catalog/002_semantic_oversplit.md.

Requires OPENAI_API_KEY in the environment (or a custom embed_fn).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from src.base import BaseChunker, Chunk

logger = logging.getLogger(__name__)

_SENTENCE_ENDINGS = ".!?"

# Maximum input text length to prevent abuse (10 MB)
_MAX_TEXT_LENGTH = 10 * 1024 * 1024


def _default_embed_fn(sentences: list[str]) -> list[list[float]]:
    """Embed *sentences* using OpenAI text-embedding-3-small.

    Args:
        sentences: List of text strings to embed.

    Returns:
        List of float vectors, one per input sentence.

    Raises:
        ImportError: If ``openai`` is not installed.
        ValueError: If OPENAI_API_KEY is not set.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package required for SemanticChunker") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is required for SemanticChunker. "
            "Set it in .env or pass a custom embed_fn."
        )

    model = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(input=sentences, model=model)
    return [item.embedding for item in response.data]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity between vectors *a* and *b*.

    Args:
        a: First embedding vector.
        b: Second embedding vector.

    Returns:
        Scalar similarity in [-1, 1].
    """
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _split_into_sentences(text: str) -> list[str]:
    """Split *text* into sentences using a simple punctuation heuristic.

    Args:
        text: Input text.

    Returns:
        Non-empty sentence strings (whitespace stripped).
    """
    sentences: list[str] = []
    current: list[str] = []

    for char in text:
        current.append(char)
        if char in _SENTENCE_ENDINGS:
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []

    remainder = "".join(current).strip()
    if remainder:
        sentences.append(remainder)

    return sentences


class SemanticChunker(BaseChunker):
    """Splits text at semantic boundary points detected via embedding similarity.

    The algorithm:
    1. Split document into sentences.
    2. Embed all sentences.
    3. Compute cosine similarity between each consecutive sentence pair.
    4. Split where similarity < *threshold* (a topic shift is detected).
    5. Enforce *min_chunk_size* by merging chunks that are too small.

    Args:
        threshold: Cosine similarity below which a split is inserted.
            Lower values = fewer, larger chunks. Range: [0, 1]. Default 0.5.
        min_chunk_size: Minimum character length of any output chunk.
            Chunks smaller than this are merged with their neighbour.
        embed_fn: Callable that takes a list of strings and returns a list of
            embedding vectors. Defaults to OpenAI text-embedding-3-small.
        metadata: Extra key-value pairs merged into every chunk's metadata.

    Raises:
        ValueError: If *threshold* is not in [0, 1].

    Example::

        chunker = SemanticChunker(threshold=0.5, min_chunk_size=200)
        chunks = chunker.chunk(text, doc_id="doc-001")
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_chunk_size: int = 200,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")

        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self.embed_fn = embed_fn or _default_embed_fn
        self._extra_metadata: dict[str, Any] = metadata or {}

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        """Split *text* at semantic boundaries.

        Args:
            text: Full document text. Returns empty list for blank input.
            doc_id: Identifier attached to every chunk.

        Returns:
            Ordered list of :class:`~src.base.Chunk` objects.

        Raises:
            ValueError: If text exceeds maximum allowed length.
        """
        if not text or not text.strip():
            return []

        if len(text) > _MAX_TEXT_LENGTH:
            raise ValueError(
                f"Input text length ({len(text):,} chars) exceeds maximum "
                f"allowed ({_MAX_TEXT_LENGTH:,} chars). Split the document first."
            )

        sentences = _split_into_sentences(text)
        if not sentences:
            return []

        if len(sentences) == 1:
            start = text.find(sentences[0])
            if start == -1:
                start = 0
            return [
                Chunk(
                    text=sentences[0],
                    doc_id=doc_id,
                    chunk_index=0,
                    start_char=start,
                    end_char=start + len(sentences[0]),
                    metadata={
                        "strategy": "semantic",
                        "threshold": self.threshold,
                        **self._extra_metadata,
                    },
                )
            ]

        embeddings = self.embed_fn(sentences)

        # Identify split points where similarity drops below threshold
        split_indices: list[int] = []
        for i in range(len(sentences) - 1):
            sim = _cosine_similarity(embeddings[i], embeddings[i + 1])
            if sim < self.threshold:
                split_indices.append(i + 1)

        # Group sentences into chunks
        groups = _group_sentences(sentences, split_indices)

        # Merge chunks that are too small (below min_chunk_size)
        groups = _enforce_min_size(groups, self.min_chunk_size)

        # Convert groups to Chunk objects with accurate character offsets
        # Use progressive cursor to avoid text.find() matching wrong occurrence
        chunks: list[Chunk] = []
        cursor = 0
        for i, group in enumerate(groups):
            chunk_text = " ".join(group)
            # Find the first sentence of this group starting from cursor
            start_char = text.find(group[0], cursor)
            if start_char == -1:
                start_char = cursor
            end_char = min(start_char + len(chunk_text), len(text))
            # Advance cursor past the first sentence to avoid re-matching
            cursor = start_char + len(group[0])

            chunks.append(
                Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_index=i,
                    start_char=start_char,
                    end_char=end_char,
                    metadata={
                        "strategy": "semantic",
                        "threshold": self.threshold,
                        "min_chunk_size": self.min_chunk_size,
                        **self._extra_metadata,
                    },
                )
            )

        return chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _group_sentences(
    sentences: list[str], split_indices: set[int] | list[int]
) -> list[list[str]]:
    """Group *sentences* into lists, starting a new group at each split index.

    Args:
        sentences: Ordered list of sentences.
        split_indices: Indices at which to begin a new group.

    Returns:
        List of sentence groups (each group is a list of sentence strings).
    """
    split_set = set(split_indices)
    groups: list[list[str]] = [[]]
    for i, s in enumerate(sentences):
        if i in split_set:
            groups.append([])
        groups[-1].append(s)
    return [g for g in groups if g]


def _enforce_min_size(groups: list[list[str]], min_size: int) -> list[list[str]]:
    """Merge groups whose joined text is shorter than *min_size* characters.

    Small groups are merged with the *next* group, except for the last group
    which is merged with the previous one.

    Args:
        groups: List of sentence groups.
        min_size: Minimum character count for a group's joined text.

    Returns:
        New list of groups with small groups merged.
    """
    if not groups:
        return groups

    merged: list[list[str]] = []
    for group in groups:
        if merged and len(" ".join(merged[-1])) < min_size:
            merged[-1].extend(group)
        else:
            merged.append(list(group))

    # Final group might still be too small — merge with previous
    if len(merged) >= 2 and len(" ".join(merged[-1])) < min_size:
        merged[-2].extend(merged.pop())

    return merged
