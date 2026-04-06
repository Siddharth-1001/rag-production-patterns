"""BM25 sparse retrieval index.

Wraps ``rank_bm25.BM25Okapi`` with:
- Tokenisation that lowercases and strips punctuation.
- A documented cold-start guard (empty corpus raises a clear error).
- A typed :class:`BM25Index` interface consistent with vector store retrieval.

Primary failure mode: cold-start crash when the corpus is empty at query time.
See failure_catalog/002_bm25_cold_start.md.
"""

from __future__ import annotations

import re
import string
from typing import Any

from rank_bm25 import BM25Okapi

from src.base import Chunk


def _tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, and split on whitespace.

    Args:
        text: Input string.

    Returns:
        List of normalised tokens.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.split()


class BM25Index:
    """BM25 keyword index over a corpus of :class:`~src.base.Chunk` objects.

    Build the index once with :meth:`build`, then call :meth:`query` as many
    times as needed without rebuilding.

    Example::

        index = BM25Index()
        index.build(chunks)
        results = index.query("transformer attention mechanism", top_k=10)
    """

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        """Build (or rebuild) the BM25 index from *chunks*.

        Args:
            chunks: Non-empty list of chunks to index.

        Raises:
            ValueError: If *chunks* is empty.
        """
        if not chunks:
            raise ValueError(
                "Cannot build BM25 index from an empty chunk list. "
                "Ensure documents are ingested and chunked before indexing."
            )

        self._chunks = list(chunks)
        tokenised_corpus = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenised_corpus)

    @property
    def is_built(self) -> bool:
        """True if the index has been built with at least one chunk."""
        return self._bm25 is not None

    def query(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        """Retrieve the top-*k* chunks most relevant to *query_text*.

        Args:
            query_text: The search query.
            top_k: Maximum number of results to return.

        Returns:
            List of ``(chunk, score)`` tuples sorted by descending BM25 score.
            Returns an empty list if the query tokenises to nothing.

        Raises:
            RuntimeError: If :meth:`build` has not been called yet.
        """
        if not self.is_built:
            raise RuntimeError(
                "BM25Index has not been built. Call .build(chunks) first."
            )

        tokens = _tokenize(query_text)
        if not tokens:
            return []

        if self._bm25 is None:
            raise RuntimeError(
                "BM25Index has not been built. Call .build(chunks) first."
            )
        scores: list[float] = self._bm25.get_scores(tokens).tolist()

        ranked = sorted(
            zip(self._chunks, scores), key=lambda x: x[1], reverse=True
        )
        return [(chunk, score) for chunk, score in ranked[:top_k] if score > 0]
