"""Vector store adapters for dense retrieval.

Provides a common :class:`VectorStore` interface backed by:
- **ChromaDB** (default) — zero-infrastructure, ideal for demos and CI.
- **FAISS** (alternative) — high-throughput production benchmarks.

Both adapters expose the same ``add`` / ``query`` interface so they are
interchangeable in the retrieval pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.base import Chunk

# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class VectorStore(ABC):
    """Abstract vector store interface.

    All implementations must support :meth:`add` and :meth:`query`.
    """

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Persist *chunks* with their pre-computed *embeddings*.

        Args:
            chunks: Chunks to store.
            embeddings: One embedding vector per chunk (same order).

        Raises:
            ValueError: If len(chunks) != len(embeddings).
        """
        ...

    @abstractmethod
    def query(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[tuple[Chunk, float]]:
        """Return the top-*k* most similar chunks to *query_embedding*.

        Args:
            query_embedding: Dense vector for the query.
            top_k: Maximum number of results.

        Returns:
            List of ``(chunk, similarity_score)`` sorted descending.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored vectors and metadata."""
        ...


# ---------------------------------------------------------------------------
# ChromaDB adapter
# ---------------------------------------------------------------------------


class ChromaVectorStore(VectorStore):
    """Dense vector store backed by ChromaDB (in-memory by default).

    Args:
        collection_name: Name of the ChromaDB collection.
        persist_directory: Optional path for on-disk persistence. If ``None``,
            an ephemeral in-memory client is used.

    Example::

        store = ChromaVectorStore()
        store.add(chunks, embeddings)
        results = store.query(query_embedding, top_k=5)
    """

    def __init__(
        self,
        collection_name: str = "rag_chunks",
        persist_directory: str | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb package required for ChromaVectorStore"
            ) from exc

        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(collection_name)
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add *chunks* and their *embeddings* to the collection.

        Args:
            chunks: Chunks to store.
            embeddings: Pre-computed embedding vectors.

        Raises:
            ValueError: If chunk and embedding counts differ.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length"
            )

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {**c.metadata, "doc_id": c.doc_id, "chunk_index": c.chunk_index}
            for c in chunks
        ]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

    def query(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[tuple[Chunk, float]]:
        """Query the collection for the nearest *top_k* chunks.

        Args:
            query_embedding: Query vector.
            top_k: Number of results.

        Returns:
            ``(chunk, distance)`` pairs sorted by ascending distance
            (lower = more similar for L2; ChromaDB returns distances by default).
        """
        if not self._chunks:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, len(self._chunks)),
            include=["distances", "metadatas"],
        )

        output: list[tuple[Chunk, float]] = []
        if results["ids"] and results["ids"][0]:
            for chunk_id, distance in zip(
                results["ids"][0], results["distances"][0], strict=True
            ):
                if chunk_id in self._chunks:
                    # Convert L2 distance to a similarity-like score [0,1]
                    score = 1.0 / (1.0 + distance)
                    output.append((self._chunks[chunk_id], score))

        return output

    def reset(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(self._collection_name)
        self._chunks.clear()


# ---------------------------------------------------------------------------
# FAISS adapter
# ---------------------------------------------------------------------------


class FAISSVectorStore(VectorStore):
    """Dense vector store backed by FAISS (flat L2 index).

    Suitable for high-throughput benchmarking.  Unlike ChromaDB this is
    purely in-memory; persistence requires pickling the instance.

    Args:
        dimension: Embedding dimensionality. Must be set before calling
            :meth:`add`. Inferred automatically from the first batch of
            embeddings if not provided.

    Example::

        store = FAISSVectorStore()
        store.add(chunks, embeddings)
        results = store.query(query_embedding, top_k=5)
    """

    def __init__(self, dimension: int | None = None) -> None:
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu package required for FAISSVectorStore"
            ) from exc

        self._dimension = dimension
        self._index: Any = None
        self._chunks: list[Chunk] = []

    def _init_index(self, dimension: int) -> None:
        import faiss

        self._dimension = dimension
        self._index = faiss.IndexFlatL2(dimension)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add *chunks* and their *embeddings* to the FAISS index.

        Args:
            chunks: Chunks to store.
            embeddings: Pre-computed embedding vectors.

        Raises:
            ValueError: If chunk and embedding counts differ, or if embedding
                dimension does not match the initialised dimension.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length"
            )

        if not embeddings:
            return

        dim = len(embeddings[0])
        if self._index is None:
            self._init_index(dim)
        elif dim != self._dimension:
            raise ValueError(
                f"Embedding dimension {dim} != index dimension {self._dimension}"
            )

        vectors = np.array(embeddings, dtype=np.float32)
        self._index.add(vectors)
        self._chunks.extend(chunks)

    def query(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[tuple[Chunk, float]]:
        """Query FAISS for the nearest *top_k* chunks.

        Args:
            query_embedding: Query vector.
            top_k: Number of results.

        Returns:
            ``(chunk, similarity_score)`` pairs, score is 1/(1+L2_distance).
        """
        if self._index is None or not self._chunks:
            return []

        k = min(top_k, len(self._chunks))
        query_vec = np.array([query_embedding], dtype=np.float32)
        distances, indices = self._index.search(query_vec, k)

        output: list[tuple[Chunk, float]] = []
        for idx, dist in zip(indices[0], distances[0], strict=True):
            if 0 <= idx < len(self._chunks):
                score = 1.0 / (1.0 + float(dist))
                output.append((self._chunks[idx], score))

        return output

    def reset(self) -> None:
        """Clear all stored vectors."""
        self._index = None
        self._chunks.clear()
        self._dimension = None
