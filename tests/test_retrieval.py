"""Tests for retrieval components.

Covers:
- BM25Index: build, query, cold-start guard, empty query
- reciprocal_rank_fusion: scoring, deduplication, tie-breaking
- ChromaVectorStore: add, query, reset
- FAISSVectorStore: add, query, reset, dimension mismatch
- HybridRetriever: end-to-end with mock embed_fn and rerank_fn
"""

from __future__ import annotations

import pytest

from src.base import Chunk
from src.retrieval.bm25 import BM25Index, _tokenize
from src.retrieval.reranker import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_store import ChromaVectorStore, FAISSVectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_chunk(text: str, doc_id: str = "doc", idx: int = 0) -> Chunk:
    return Chunk(
        text=text,
        doc_id=doc_id,
        chunk_index=idx,
        start_char=0,
        end_char=len(text),
    )


SAMPLE_CHUNKS = [
    make_chunk("The transformer architecture revolutionised NLP", idx=0),
    make_chunk("Attention mechanisms allow models to focus on relevant tokens", idx=1),
    make_chunk("BERT uses bidirectional transformers for pre-training", idx=2),
    make_chunk("GPT is an autoregressive language model", idx=3),
    make_chunk("The sky is blue and the grass is green", idx=4),
]

SAMPLE_EMBEDDINGS: list[list[float]] = [
    [1.0, 0.0, 0.0],
    [0.9, 0.1, 0.0],
    [0.8, 0.2, 0.0],
    [0.7, 0.3, 0.0],
    [0.0, 0.0, 1.0],  # orthogonal — unrelated to NLP queries
]

QUERY_EMBEDDING = [0.95, 0.05, 0.0]  # close to first two chunks


# ---------------------------------------------------------------------------
# _tokenize helper
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_lowercases(self) -> None:
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_strips_punctuation(self) -> None:
        assert _tokenize("hello, world!") == ["hello", "world"]

    def test_empty_string(self) -> None:
        assert _tokenize("") == []

    def test_whitespace_only(self) -> None:
        assert _tokenize("   ") == []


# ---------------------------------------------------------------------------
# BM25Index
# ---------------------------------------------------------------------------


class TestBM25Index:
    def test_build_and_query(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        results = index.query("transformer architecture", top_k=3)
        assert len(results) > 0
        assert all(isinstance(c, Chunk) for c, _ in results)

    def test_query_returns_relevant_chunk_first(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        results = index.query("transformer")
        # First result should contain "transformer"
        assert "transformer" in results[0][0].text.lower()

    def test_cold_start_raises_runtime_error(self) -> None:
        index = BM25Index()
        with pytest.raises(RuntimeError, match="build"):
            index.query("anything")

    def test_empty_corpus_raises_value_error(self) -> None:
        index = BM25Index()
        with pytest.raises(ValueError, match="empty"):
            index.build([])

    def test_empty_query_returns_empty(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        assert index.query("") == []

    def test_punctuation_only_query_returns_empty(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        assert index.query("!!!") == []

    def test_is_built_false_before_build(self) -> None:
        assert not BM25Index().is_built

    def test_is_built_true_after_build(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        assert index.is_built

    def test_top_k_respected(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        results = index.query("attention", top_k=2)
        assert len(results) <= 2

    def test_rebuild_replaces_corpus(self) -> None:
        index = BM25Index()
        index.build(SAMPLE_CHUNKS)
        # BM25 IDF is zero when every document contains the term (N==df),
        # so we need 3+ documents for the query term to score positively.
        new_chunks = [
            make_chunk("completely different content about cooking recipes", idx=0),
            make_chunk("unrelated document about cars and engines", idx=1),
            make_chunk("another unrelated piece about gardening tips", idx=2),
        ]
        index.build(new_chunks)
        results = index.query("cooking")
        assert len(results) > 0
        # Verify old corpus is gone — "transformer" should score 0
        old_results = index.query("transformer attention")
        assert len(old_results) == 0


# ---------------------------------------------------------------------------
# reciprocal_rank_fusion
# ---------------------------------------------------------------------------


class TestRRF:
    def test_single_list(self) -> None:
        chunks = SAMPLE_CHUNKS[:3]
        result = reciprocal_rank_fusion([chunks])
        assert len(result) == 3
        # First in input should rank highest
        assert result[0][0].chunk_id == chunks[0].chunk_id

    def test_two_lists_deduplication(self) -> None:
        list_a = SAMPLE_CHUNKS[:3]
        list_b = SAMPLE_CHUNKS[1:4]  # overlap on indices 1 and 2
        result = reciprocal_rank_fusion([list_a, list_b])
        ids = [c.chunk_id for c, _ in result]
        assert len(ids) == len(set(ids))  # no duplicates

    def test_scores_are_positive(self) -> None:
        result = reciprocal_rank_fusion([SAMPLE_CHUNKS[:3], SAMPLE_CHUNKS[2:5]])
        assert all(score > 0 for _, score in result)

    def test_descending_order(self) -> None:
        result = reciprocal_rank_fusion([SAMPLE_CHUNKS])
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_empty_lists(self) -> None:
        result = reciprocal_rank_fusion([[], []])
        assert result == []

    def test_tie_breaking_by_appearance_in_more_lists(self) -> None:
        """A chunk appearing in both lists should outrank one in only one."""
        shared = SAMPLE_CHUNKS[0]
        list_a = [shared, SAMPLE_CHUNKS[1]]
        list_b = [shared, SAMPLE_CHUNKS[2]]
        result = reciprocal_rank_fusion([list_a, list_b])
        # shared chunk should be first
        assert result[0][0].chunk_id == shared.chunk_id


# ---------------------------------------------------------------------------
# ChromaVectorStore
# ---------------------------------------------------------------------------


class TestChromaVectorStore:
    def test_add_and_query(self) -> None:
        store = ChromaVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        results = store.query(QUERY_EMBEDDING, top_k=3)
        assert len(results) > 0
        assert all(isinstance(c, Chunk) for c, _ in results)

    def test_query_empty_store_returns_empty(self) -> None:
        store = ChromaVectorStore()
        results = store.query(QUERY_EMBEDDING, top_k=5)
        assert results == []

    def test_reset_clears_store(self) -> None:
        store = ChromaVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        store.reset()
        assert store.query(QUERY_EMBEDDING, top_k=5) == []

    def test_mismatched_lengths_raise(self) -> None:
        store = ChromaVectorStore()
        with pytest.raises(ValueError, match="same length"):
            store.add(SAMPLE_CHUNKS[:2], SAMPLE_EMBEDDINGS[:3])

    def test_top_k_respected(self) -> None:
        store = ChromaVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        results = store.query(QUERY_EMBEDDING, top_k=2)
        assert len(results) <= 2

    def test_scores_are_positive(self) -> None:
        store = ChromaVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        results = store.query(QUERY_EMBEDDING, top_k=5)
        assert all(score > 0 for _, score in results)


# ---------------------------------------------------------------------------
# FAISSVectorStore
# ---------------------------------------------------------------------------


class TestFAISSVectorStore:
    def test_add_and_query(self) -> None:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        results = store.query(QUERY_EMBEDDING, top_k=3)
        assert len(results) > 0

    def test_query_before_add_returns_empty(self) -> None:
        store = FAISSVectorStore()
        assert store.query(QUERY_EMBEDDING, top_k=5) == []

    def test_reset_clears_store(self) -> None:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        store.reset()
        assert store.query(QUERY_EMBEDDING, top_k=5) == []

    def test_dimension_mismatch_raises(self) -> None:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS[:1], [[1.0, 0.0, 0.0]])  # dim=3
        with pytest.raises(ValueError, match="dimension"):
            store.add(SAMPLE_CHUNKS[1:2], [[1.0, 0.0]])  # dim=2

    def test_empty_embeddings_no_op(self) -> None:
        store = FAISSVectorStore()
        store.add([], [])  # should not raise
        assert store.query(QUERY_EMBEDDING, top_k=5) == []

    def test_top_k_respected(self) -> None:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        results = store.query(QUERY_EMBEDDING, top_k=2)
        assert len(results) <= 2


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------


class TestHybridRetriever:
    def _make_retriever(self) -> HybridRetriever:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)

        bm25 = BM25Index()
        bm25.build(SAMPLE_CHUNKS)

        def embed_fn(query: str) -> list[float]:
            return QUERY_EMBEDDING

        def rerank_fn(
            query: str, chunks: list[Chunk]
        ) -> list[tuple[Chunk, float]]:
            return [(c, 1.0 / (i + 1)) for i, c in enumerate(chunks)]

        return HybridRetriever(
            vector_store=store,
            bm25_index=bm25,
            embed_fn=embed_fn,
            top_k_per_retriever=5,
            rerank_top_n=5,
            rerank_fn=rerank_fn,
        )

    def test_retrieve_returns_chunks(self) -> None:
        retriever = self._make_retriever()
        results = retriever.retrieve("transformer attention", top_k=3)
        assert len(results) > 0
        assert all(isinstance(c, Chunk) for c, _ in results)

    def test_top_k_respected(self) -> None:
        retriever = self._make_retriever()
        results = retriever.retrieve("attention", top_k=2)
        assert len(results) <= 2

    def test_skip_rerank_with_zero_rerank_top_n(self) -> None:
        store = FAISSVectorStore()
        store.add(SAMPLE_CHUNKS, SAMPLE_EMBEDDINGS)
        bm25 = BM25Index()
        bm25.build(SAMPLE_CHUNKS)

        retriever = HybridRetriever(
            vector_store=store,
            bm25_index=bm25,
            embed_fn=lambda q: QUERY_EMBEDDING,
            rerank_top_n=0,
        )
        results = retriever.retrieve("transformer", top_k=3)
        assert len(results) <= 3
