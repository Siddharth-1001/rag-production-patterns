"""Hybrid retrieval: Reciprocal Rank Fusion + cross-encoder re-ranking.

Pipeline:
1. Dense retrieval via :class:`~src.retrieval.vector_store.VectorStore`.
2. Sparse retrieval via :class:`~src.retrieval.bm25.BM25Index`.
3. RRF fusion of the two ranked lists.
4. Cross-encoder re-ranking of the top-N fused candidates.

References:
- RRF: Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and
  individual Rank Learning Methods", SIGIR 2009.
- Re-ranker: sentence-transformers ``cross-encoder/ms-marco-MiniLM-L-6-v2``.

See docs/adr/002_reranker_model.md for the latency/quality trade-off ADR.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Callable

from src.base import Chunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

RRF_K = 60  # Standard constant; higher = less weight on rank position
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def reciprocal_rank_fusion(
    result_lists: list[list[Chunk]],
    k: int = RRF_K,
) -> list[tuple[Chunk, float]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Score formula: score(d) = Σ 1 / (k + rank_i(d))

    Args:
        result_lists: Multiple ordered lists of chunks (each list is one
            retriever's ranked output, best first).
        k: RRF constant. Default 60.

    Returns:
        List of ``(chunk, rrf_score)`` sorted by descending RRF score.
        Deduplicates by ``chunk.chunk_id``.
    """
    scores: dict[str, float] = defaultdict(float)
    id_to_chunk: dict[str, Chunk] = {}

    for result_list in result_lists:
        for rank, chunk in enumerate(result_list, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            id_to_chunk[chunk.chunk_id] = chunk

    return sorted(
        [(id_to_chunk[cid], score) for cid, score in scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )


# ---------------------------------------------------------------------------
# Cross-encoder re-ranker
# ---------------------------------------------------------------------------


def _default_rerank_fn(
    query: str,
    chunks: list[Chunk],
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> list[tuple[Chunk, float]]:
    """Re-rank *chunks* for *query* using a cross-encoder model.

    Args:
        query: The search query.
        chunks: Candidate chunks to re-rank.
        model_name: Cross-encoder model name from HuggingFace.

    Returns:
        Chunks sorted by descending cross-encoder score.

    Raises:
        ImportError: If ``sentence-transformers`` is not installed.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers required for re-ranking"
        ) from exc

    model = CrossEncoder(model_name)
    pairs = [(query, c.text) for c in chunks]
    scores: list[float] = model.predict(pairs).tolist()

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [(chunk, score) for chunk, score in ranked]


# ---------------------------------------------------------------------------
# Hybrid retriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """Combines dense + sparse retrieval with RRF fusion and cross-encoder re-ranking.

    Args:
        vector_store: Built vector store for dense retrieval.
        bm25_index: Built BM25 index for sparse retrieval.
        embed_fn: Callable that embeds a single query string into a vector.
        top_k_per_retriever: Number of candidates fetched from each retriever
            before RRF fusion.
        rerank_top_n: Number of fused candidates passed to the re-ranker.
            Use 0 to skip re-ranking.
        rerank_fn: Custom re-rank callable. Defaults to cross-encoder/ms-marco.
        reranker_model: Cross-encoder model name (only used when rerank_fn is None).

    Example::

        retriever = HybridRetriever(
            vector_store=chroma_store,
            bm25_index=bm25,
            embed_fn=embed_query,
        )
        results = retriever.retrieve("What is attention?", top_k=5)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        embed_fn: Callable[[str], list[float]],
        top_k_per_retriever: int = 20,
        rerank_top_n: int = 20,
        rerank_fn: Callable[[str, list[Chunk]], list[tuple[Chunk, float]]]
        | None = None,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embed_fn = embed_fn
        self.top_k_per_retriever = top_k_per_retriever
        self.rerank_top_n = rerank_top_n
        if rerank_fn is not None:
            self.rerank_fn = rerank_fn
        else:
            self.rerank_fn = lambda q, c: _default_rerank_fn(q, c, reranker_model)

    def retrieve(
        self, query: str, top_k: int = 5
    ) -> list[tuple[Chunk, float]]:
        """Retrieve the top-*k* chunks most relevant to *query*.

        Pipeline: dense → sparse → RRF fusion → cross-encoder re-rank.

        Args:
            query: Natural language search query.
            top_k: Number of final results to return.

        Returns:
            List of ``(chunk, score)`` sorted by descending relevance.
        """
        # 1. Dense retrieval
        query_embedding = self.embed_fn(query)
        dense_results = self.vector_store.query(
            query_embedding, top_k=self.top_k_per_retriever
        )
        dense_chunks = [c for c, _ in dense_results]

        # 2. Sparse retrieval
        sparse_results = self.bm25_index.query(
            query, top_k=self.top_k_per_retriever
        )
        sparse_chunks = [c for c, _ in sparse_results]

        # 3. RRF fusion
        fused = reciprocal_rank_fusion([dense_chunks, sparse_chunks])
        fused_chunks = [c for c, _ in fused]

        # 4. Re-rank the top-N candidates (or return fused if skipping re-rank)
        if self.rerank_top_n <= 0:
            return fused[:top_k]

        candidates = fused_chunks[: self.rerank_top_n]
        if not candidates:
            return []

        reranked = self.rerank_fn(query, candidates)
        return reranked[:top_k]
