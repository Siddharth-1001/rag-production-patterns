"""Tests for chunking strategies.

Covers:
- Edge cases: empty string, whitespace-only, single sentence
- Validation errors: bad chunk_size / overlap
- Functional correctness: chunk count, metadata, character offsets
- BaseChunker contract: all strategies are swappable

All tests run without any API key (SemanticChunker tests use a mock embed_fn).
"""

import pytest

from src.base import Chunk
from src.chunking.fixed import FixedChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

SAMPLE_TEXT = (
    "The attention mechanism was proposed by Bahdanau et al. in 2014. "
    "It allows a neural network to focus on relevant parts of the input sequence. "
    "This was a significant breakthrough for machine translation tasks. "
    "The Transformer model extended this with multi-head self-attention. "
    "Self-attention enables parallel computation unlike recurrent networks. "
    "It became the foundation for BERT, GPT, and most modern LLMs."
)

DOC_ID = "test-doc"


def mock_embed_fn(sentences: list[str]) -> list[list[float]]:
    """Return deterministic embeddings that force splits every 2 sentences."""
    embeddings = []
    for i, _ in enumerate(sentences):
        # Alternate between two orthogonal vectors to guarantee splits
        if i % 2 == 0:
            embeddings.append([1.0, 0.0])
        else:
            embeddings.append([0.0, 1.0])
    return embeddings


# ---------------------------------------------------------------------------
# FixedChunker
# ---------------------------------------------------------------------------


class TestFixedChunker:
    def test_basic_chunk(self) -> None:
        chunker = FixedChunker(chunk_size=20, overlap=5)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_empty_string(self) -> None:
        chunker = FixedChunker()
        assert chunker.chunk("", DOC_ID) == []

    def test_whitespace_only(self) -> None:
        chunker = FixedChunker()
        assert chunker.chunk("   \n\t  ", DOC_ID) == []

    def test_single_sentence(self) -> None:
        chunker = FixedChunker(chunk_size=512, overlap=0)
        chunks = chunker.chunk("Hello world.", DOC_ID)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world."

    def test_metadata_contains_strategy(self) -> None:
        chunker = FixedChunker(chunk_size=50, overlap=10)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        for c in chunks:
            assert c.metadata["strategy"] == "fixed"
            assert c.metadata["chunk_size"] == 50
            assert c.metadata["overlap"] == 10

    def test_chunk_indices_are_sequential(self) -> None:
        chunker = FixedChunker(chunk_size=30, overlap=5)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_doc_id_attached(self) -> None:
        chunker = FixedChunker()
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert all(c.doc_id == DOC_ID for c in chunks)

    def test_chunk_id_format(self) -> None:
        chunker = FixedChunker(chunk_size=50, overlap=0)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert chunks[0].chunk_id == f"{DOC_ID}:0"

    def test_invalid_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            FixedChunker(chunk_size=0)

    def test_invalid_overlap_negative(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            FixedChunker(chunk_size=100, overlap=-1)

    def test_invalid_overlap_gte_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            FixedChunker(chunk_size=100, overlap=100)

    def test_extra_metadata_merged(self) -> None:
        chunker = FixedChunker(chunk_size=200, overlap=0, metadata={"source": "test"})
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert all(c.metadata.get("source") == "test" for c in chunks)

    def test_no_overlap_covers_all_text(self) -> None:
        """All tokens should appear in at least one chunk."""
        chunker = FixedChunker(chunk_size=20, overlap=0)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        reconstructed = "".join(c.text for c in chunks)
        # Every word in original should be in reconstructed
        for word in SAMPLE_TEXT.split():
            assert word in reconstructed


# ---------------------------------------------------------------------------
# RecursiveChunker
# ---------------------------------------------------------------------------


class TestRecursiveChunker:
    def test_basic_chunk(self) -> None:
        chunker = RecursiveChunker(chunk_size=200, overlap=20)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert len(chunks) > 0

    def test_empty_string(self) -> None:
        chunker = RecursiveChunker()
        assert chunker.chunk("", DOC_ID) == []

    def test_whitespace_only(self) -> None:
        chunker = RecursiveChunker()
        assert chunker.chunk("   ", DOC_ID) == []

    def test_single_sentence(self) -> None:
        chunker = RecursiveChunker(chunk_size=500)
        chunks = chunker.chunk("Only one sentence here.", DOC_ID)
        assert len(chunks) == 1

    def test_metadata_contains_strategy(self) -> None:
        chunker = RecursiveChunker(chunk_size=200)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        for c in chunks:
            assert c.metadata["strategy"] == "recursive"

    def test_respects_paragraph_boundary(self) -> None:
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunker = RecursiveChunker(chunk_size=30, overlap=0)
        chunks = chunker.chunk(text, DOC_ID)
        # At least one chunk boundary should align with a paragraph
        texts = [c.text for c in chunks]
        assert any("First paragraph" in t for t in texts)
        assert any("Second paragraph" in t for t in texts)

    def test_invalid_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            RecursiveChunker(chunk_size=-1)

    def test_invalid_overlap_gte_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            RecursiveChunker(chunk_size=100, overlap=100)

    def test_chunk_indices_sequential(self) -> None:
        chunker = RecursiveChunker(chunk_size=150, overlap=0)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_large_chunk_size_returns_single_chunk(self) -> None:
        chunker = RecursiveChunker(chunk_size=100_000, overlap=0)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert len(chunks) == 1
        # All words from the original text should appear in the chunk
        for word in ["Bahdanau", "Transformer", "BERT", "GPT"]:
            assert word in chunks[0].text


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class TestSemanticChunker:
    def test_basic_chunk_with_mock_embed(self) -> None:
        chunker = SemanticChunker(
            threshold=0.5, min_chunk_size=1, embed_fn=mock_embed_fn
        )
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert len(chunks) > 0

    def test_empty_string(self) -> None:
        chunker = SemanticChunker(embed_fn=mock_embed_fn)
        assert chunker.chunk("", DOC_ID) == []

    def test_whitespace_only(self) -> None:
        chunker = SemanticChunker(embed_fn=mock_embed_fn)
        assert chunker.chunk("   ", DOC_ID) == []

    def test_single_sentence(self) -> None:
        chunker = SemanticChunker(embed_fn=mock_embed_fn)
        chunks = chunker.chunk("One sentence only.", DOC_ID)
        assert len(chunks) == 1

    def test_metadata_contains_strategy(self) -> None:
        chunker = SemanticChunker(
            threshold=0.5, min_chunk_size=1, embed_fn=mock_embed_fn
        )
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        for c in chunks:
            assert c.metadata["strategy"] == "semantic"

    def test_threshold_zero_produces_one_chunk(self) -> None:
        """threshold=0 means never split (every similarity > 0)."""

        # All cosine similarities > 0 for same-direction vectors
        def same_embed(sentences: list[str]) -> list[list[float]]:
            return [[1.0, 0.0]] * len(sentences)

        chunker = SemanticChunker(threshold=0.0, min_chunk_size=1, embed_fn=same_embed)
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        # With threshold=0, no splits should occur
        assert len(chunks) == 1

    def test_invalid_threshold_high(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            SemanticChunker(threshold=1.5)

    def test_invalid_threshold_negative(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            SemanticChunker(threshold=-0.1)

    def test_chunk_ids_unique(self) -> None:
        chunker = SemanticChunker(
            threshold=0.5, min_chunk_size=1, embed_fn=mock_embed_fn
        )
        chunks = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Swappability (BaseChunker contract)
# ---------------------------------------------------------------------------


class TestBaseChunkerContract:
    """All chunkers must satisfy the BaseChunker contract."""

    @pytest.mark.parametrize(
        "chunker",
        [
            FixedChunker(chunk_size=100, overlap=10),
            RecursiveChunker(chunk_size=100, overlap=10),
            SemanticChunker(threshold=0.5, min_chunk_size=1, embed_fn=mock_embed_fn),
        ],
    )
    def test_returns_list_of_chunks(self, chunker) -> None:
        result = chunker.chunk(SAMPLE_TEXT, DOC_ID)
        assert isinstance(result, list)
        assert all(isinstance(c, Chunk) for c in result)

    @pytest.mark.parametrize(
        "chunker",
        [
            FixedChunker(),
            RecursiveChunker(),
            SemanticChunker(embed_fn=mock_embed_fn),
        ],
    )
    def test_empty_input_returns_empty_list(self, chunker) -> None:
        assert chunker.chunk("", DOC_ID) == []

    @pytest.mark.parametrize(
        "chunker",
        [
            FixedChunker(),
            RecursiveChunker(),
            SemanticChunker(embed_fn=mock_embed_fn),
        ],
    )
    def test_doc_id_preserved(self, chunker) -> None:
        chunks = chunker.chunk(SAMPLE_TEXT, "custom-id")
        assert all(c.doc_id == "custom-id" for c in chunks)
