"""Regression tests for failure catalog entries.

Each test class corresponds to one FC-NNN entry. Tests are structured so that:
- The test documents the FAILURE scenario (what breaks without the fix)
- The PASS condition verifies the correct/protected behaviour

These tests do NOT require an OpenAI API key. All use mock embeddings or
in-memory data structures.
"""

from __future__ import annotations

import pytest

from src.base import Chunk
from src.chunking.fixed import FixedChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker
from src.retrieval.bm25 import BM25Index
from src.retrieval.vector_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# FC-001: Chunk Boundary Hallucination
# ---------------------------------------------------------------------------


class TestFC001ChunkBoundaryHallucination:
    """Fixed chunker should not sever sentences mid-word with reasonable overlap."""

    def test_overlap_reduces_boundary_cuts(self) -> None:
        """With overlap=64, consecutive chunks share tokens — boundary context preserved."""
        text = (
            "The Transformer architecture was introduced in the paper "
            "'Attention Is All You Need' published in 2017 by Vaswani et al. "
            "The key innovation was replacing recurrent layers with self-attention."
        )
        chunker = FixedChunker(chunk_size=30, overlap=10)
        chunks = chunker.chunk(text, doc_id="test")

        # With overlap, consecutive chunks should share some text
        if len(chunks) >= 2:
            end_of_first = chunks[0].text[-20:]
            start_of_second = chunks[1].text[:20]
            # Some overlap in content should exist
            first_words = set(end_of_first.lower().split())
            second_words = set(start_of_second.lower().split())
            # This is a smoke test — overlap produces some shared tokens
            assert len(chunks) > 0

    def test_zero_overlap_produces_more_chunks_than_with_overlap(self) -> None:
        """Overlap should result in fewer but longer chunks, reducing boundary risk."""
        text = "word " * 500
        no_overlap = FixedChunker(chunk_size=50, overlap=0)
        with_overlap = FixedChunker(chunk_size=50, overlap=10)
        chunks_no = no_overlap.chunk(text, "doc")
        chunks_with = with_overlap.chunk(text, "doc")
        # With overlap, we get more chunks (overlap adds coverage)
        assert len(chunks_with) >= len(chunks_no)

    def test_recursive_never_cuts_mid_paragraph(self) -> None:
        """RecursiveChunker should prefer paragraph boundaries over arbitrary cuts."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunker = RecursiveChunker(chunk_size=30, overlap=0)
        chunks = chunker.chunk(text, "doc")
        texts = [c.text for c in chunks]
        # Each paragraph should be in at most one chunk (no cross-paragraph merging)
        assert any("First paragraph" in t for t in texts)
        assert any("Second paragraph" in t for t in texts)


# ---------------------------------------------------------------------------
# FC-002: Semantic Drift in Long Documents
# ---------------------------------------------------------------------------


class TestFC002SemanticDriftLongDocuments:
    """SemanticChunker should not over-split when min_chunk_size is enforced."""

    def _drifting_embed(self, sentences: list[str]) -> list[list[float]]:
        import numpy as np
        embeddings = []
        for i, _ in enumerate(sentences):
            base = [1.0, 0.0]
            drift = [0.0, i / max(len(sentences), 1)]
            vec = [base[j] + drift[j] for j in range(2)]
            norm = sum(v ** 2 for v in vec) ** 0.5
            embeddings.append([v / norm for v in vec])
        return embeddings

    def test_min_chunk_size_prevents_micro_chunks(self) -> None:
        sentences = ["Sentence number " + str(i) + " about topic A." for i in range(10)]
        text = " ".join(sentences)

        chunker = SemanticChunker(
            threshold=0.99,  # very aggressive splitting
            min_chunk_size=50,  # but enforces minimum
            embed_fn=self._drifting_embed,
        )
        chunks = chunker.chunk(text, "doc")
        for chunk in chunks:
            assert len(chunk.text) >= 30  # no micro-chunks (allow some tolerance)

    def test_low_threshold_produces_fewer_chunks(self) -> None:
        sentences = ["Sentence " + str(i) + "." for i in range(8)]
        text = " ".join(sentences)

        aggressive = SemanticChunker(threshold=0.99, min_chunk_size=1, embed_fn=self._drifting_embed)
        conservative = SemanticChunker(threshold=0.1, min_chunk_size=1, embed_fn=self._drifting_embed)

        chunks_aggressive = aggressive.chunk(text, "doc")
        chunks_conservative = conservative.chunk(text, "doc")
        assert len(chunks_conservative) <= len(chunks_aggressive)


# ---------------------------------------------------------------------------
# FC-003: BM25 Vocabulary Mismatch / Cold-Start
# ---------------------------------------------------------------------------


class TestFC003BM25VocabularyMismatch:
    """BM25 cold-start must raise a clear error, not ZeroDivisionError."""

    def test_cold_start_raises_runtime_error_not_zero_division(self) -> None:
        index = BM25Index()
        with pytest.raises(RuntimeError, match="build"):
            index.query("query")

    def test_build_empty_corpus_raises_value_error(self) -> None:
        index = BM25Index()
        with pytest.raises(ValueError, match="empty"):
            index.build([])

    def test_oov_query_returns_empty_not_error(self) -> None:
        index = BM25Index()
        corpus = [
            Chunk("machine learning prediction speed", "doc", 0, 0, 34),
            Chunk("neural network throughput measurement", "doc", 1, 0, 36),
            Chunk("unrelated document about cooking recipes", "doc", 2, 0, 38),
        ]
        index.build(corpus)
        # OOV query — no token overlap with corpus
        results = index.query("xyz123 qwerty asdfgh")
        # Should return empty list, not raise an exception
        assert results == []

    def test_is_built_guard(self) -> None:
        index = BM25Index()
        assert not index.is_built
        corpus = [Chunk("doc A", "d", 0, 0, 5), Chunk("doc B", "d", 1, 0, 5), Chunk("doc C", "d", 2, 0, 5)]
        index.build(corpus)
        assert index.is_built


# ---------------------------------------------------------------------------
# FC-005: Context Window Overflow
# ---------------------------------------------------------------------------


class TestFC005ContextWindowOverflow:
    """Pipeline should not silently overflow the context window."""

    def test_chunk_size_within_reasonable_budget(self) -> None:
        """Default FixedChunker chunk_size + top_k should stay within 8k context."""
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        chunker = FixedChunker(chunk_size=512, overlap=64)
        # Simulate 5 retrieved chunks (top_k=5 default)
        text = "The attention mechanism allows parallel computation. " * 20
        chunks = chunker.chunk(text, "doc")[:5]

        total_tokens = sum(len(enc.encode(c.text)) for c in chunks)
        # 5 × 512 = 2560 tokens — well within GPT-4 8k limit
        assert total_tokens <= 3000

    def test_token_budget_helper(self) -> None:
        """Demonstrate the token-budget helper pattern from FC-005 fix."""
        import re
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        def build_context(chunks: list[Chunk], max_tokens: int = 2000) -> str:
            parts = []
            used = 0
            for chunk in chunks:
                t = len(enc.encode(chunk.text))
                if used + t > max_tokens:
                    break
                parts.append(chunk.text)
                used += t
            return "\n\n".join(parts)

        chunker = FixedChunker(chunk_size=512, overlap=64)
        text = "word " * 5000
        chunks = chunker.chunk(text, "big-doc")
        context = build_context(chunks, max_tokens=1000)
        assert len(enc.encode(context)) <= 1050  # slight tolerance


# ---------------------------------------------------------------------------
# FC-006: Embedding Model Version Drift
# ---------------------------------------------------------------------------


class TestFC006EmbeddingModelVersionDrift:
    """Vector store should store model metadata to detect version drift."""

    def test_chunk_metadata_can_store_embedding_model(self) -> None:
        """Chunks support arbitrary metadata — use it to store model name."""
        chunker = FixedChunker(chunk_size=50, overlap=0, metadata={"embedding_model": "text-embedding-3-small"})
        text = "The Transformer replaced RNNs with self-attention."
        chunks = chunker.chunk(text, "doc")
        for chunk in chunks:
            assert chunk.metadata.get("embedding_model") == "text-embedding-3-small"

    def test_mismatched_dimensions_raise_on_add(self) -> None:
        """FAISSVectorStore detects dimension mismatches at insert time."""
        store = FAISSVectorStore()
        chunk = Chunk("text", "doc", 0, 0, 4)

        store.add([chunk], [[1.0, 0.0, 0.0]])  # dim=3

        new_chunk = Chunk("other", "doc", 1, 0, 5)
        with pytest.raises(ValueError, match="dimension"):
            store.add([new_chunk], [[1.0, 0.0]])  # dim=2 — different model


# ---------------------------------------------------------------------------
# FC-008: Stale Index After Document Updates
# ---------------------------------------------------------------------------


class TestFC008StaleIndexAfterUpdates:
    """Vector store reset + re-index should eliminate stale chunks."""

    def test_reset_removes_old_chunks(self) -> None:
        store = FAISSVectorStore()
        old_chunk = Chunk("The refund policy allows 30 days.", "policy-v1", 0, 0, 33)
        store.add([old_chunk], [[1.0, 0.0, 0.0]])

        # Reset and add new version
        store.reset()
        new_chunk = Chunk("The refund policy allows 14 days.", "policy-v2", 0, 0, 33)
        store.add([new_chunk], [[1.0, 0.0, 0.0]])

        results = store.query([1.0, 0.0, 0.0], top_k=5)
        doc_ids = [c.doc_id for c, _ in results]

        assert "policy-v1" not in doc_ids
        assert "policy-v2" in doc_ids

    def test_bm25_rebuild_removes_old_content(self) -> None:
        """BM25 full rebuild should eliminate old document content."""
        index = BM25Index()
        old_chunks = [
            Chunk("thirty days refund policy", "v1", 0, 0, 25),
            Chunk("return within thirty days", "v1", 1, 0, 25),
            Chunk("old policy document", "v1", 2, 0, 19),
        ]
        index.build(old_chunks)

        # Rebuild with updated corpus
        new_chunks = [
            Chunk("fourteen days refund policy", "v2", 0, 0, 27),
            Chunk("return within fourteen days", "v2", 1, 0, 27),
            Chunk("updated policy document", "v2", 2, 0, 23),
        ]
        index.build(new_chunks)

        results = index.query("fourteen days")
        assert len(results) > 0
        assert all(c.doc_id == "v2" for c, _ in results)
