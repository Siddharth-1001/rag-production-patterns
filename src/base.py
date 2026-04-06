"""Base interfaces and shared data types for rag-production-patterns.

All pipeline components depend on these contracts. Keeping them in a single
module prevents circular imports and makes the interface boundary explicit.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A single chunk of text produced by a chunking strategy.

    Attributes:
        text: The actual chunk content.
        doc_id: Identifier of the source document.
        chunk_index: Zero-based position of this chunk within the document.
        start_char: Character offset where the chunk starts in the original text.
        end_char: Character offset where the chunk ends in the original text.
        metadata: Arbitrary key-value pairs for downstream use (e.g. page number,
            source URL, chunking strategy name).
    """

    text: str
    doc_id: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        """Stable unique identifier composed of doc_id and chunk_index."""
        return f"{self.doc_id}:{self.chunk_index}"

    def __len__(self) -> int:
        return len(self.text)


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies.

    Concrete implementations must be swappable without changes to downstream
    code. The only required method is :meth:`chunk`.

    Example::

        chunker = FixedChunker(chunk_size=512, overlap=64)
        chunks = chunker.chunk(text, doc_id="my-doc")
    """

    @abstractmethod
    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        """Split *text* into a list of :class:`Chunk` objects.

        Args:
            text: Full document text to split. May be empty.
            doc_id: Identifier to attach to every produced chunk.

        Returns:
            An ordered list of chunks. Returns an empty list when *text* is
            empty or contains only whitespace.
        """
        ...
