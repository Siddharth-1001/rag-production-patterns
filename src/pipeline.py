"""End-to-end RAG pipeline orchestration.

Composes all five pipeline stages into a single callable interface:

  Ingestion → Chunking → Indexing → Retrieval → (Evaluation)

This module is the main entry point for running the full pipeline.  Individual
stages can be imported and used independently.

Example::

    from src.pipeline import RAGPipeline
    from src.chunking import FixedChunker
    from src.document_loader import DocumentLoader

    loader = DocumentLoader()
    docs = loader.load_directory("my_docs/", glob="**/*.md")

    pipeline = RAGPipeline(chunker=FixedChunker(), openai_api_key="sk-...")
    pipeline.ingest_documents(docs)
    # or ingest raw text dicts directly:
    pipeline.ingest(texts={"doc-001": document_text})
    results = pipeline.query("What is attention mechanism?", top_k=5)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from src.base import BaseChunker, Chunk
from src.chunking.fixed import FixedChunker
from src.document_loader import Document
from src.retrieval.bm25 import BM25Index
from src.retrieval.reranker import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore, VectorStore

logger = logging.getLogger(__name__)

# Maximum number of documents per ingest call to prevent abuse
_MAX_INGEST_BATCH = 10_000

EmbedFn = Callable[[str | list[str]], list[float] | list[list[float]]]


def _build_embed_fn(
    api_key: str,
    model: str = "text-embedding-3-small",
) -> EmbedFn:
    """Return an embedding function backed by the OpenAI API.

    Args:
        api_key: OpenAI API key.
        model: Embedding model name.

    Returns:
        A callable that accepts a single string or list of strings and returns
        the corresponding embedding(s).
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    def embed(text: str | list[str]) -> list[float] | list[list[float]]:
        inputs = [text] if isinstance(text, str) else text
        response = client.embeddings.create(input=inputs, model=model)
        vectors = [item.embedding for item in response.data]
        return vectors[0] if isinstance(text, str) else vectors

    return embed


class RAGPipeline:
    """Full RAG pipeline: ingest, chunk, index, retrieve.

    Args:
        chunker: A :class:`~src.base.BaseChunker` instance. Defaults to
            :class:`~src.chunking.fixed.FixedChunker`.
        vector_store: Vector store for dense retrieval. Defaults to
            :class:`~src.retrieval.vector_store.ChromaVectorStore`.
        openai_api_key: OpenAI API key. Falls back to ``OPENAI_API_KEY``
            environment variable.
        embedding_model: Model used to embed chunks and queries.
        top_k_per_retriever: Candidates fetched per retriever before RRF.
        rerank_top_n: Candidates passed to the cross-encoder re-ranker.

    Example::

        pipeline = RAGPipeline()
        pipeline.ingest({"doc-1": "Your document text..."})
        results = pipeline.query("Your question?", top_k=5)
        for chunk, score in results:
            print(f"[{score:.3f}] {chunk.text[:80]}")
    """

    def __init__(
        self,
        chunker: BaseChunker | None = None,
        vector_store: VectorStore | None = None,
        openai_api_key: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        top_k_per_retriever: int = 20,
        rerank_top_n: int = 20,
    ) -> None:
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OpenAI API key is required. "
                "Pass openai_api_key= or set OPENAI_API_KEY."
            )

        self.chunker: BaseChunker = chunker or FixedChunker()
        self.vector_store: VectorStore = vector_store or ChromaVectorStore()
        self.bm25 = BM25Index()
        self._embed: EmbedFn = _build_embed_fn(api_key, embedding_model)
        self._top_k_per_retriever = top_k_per_retriever
        self._rerank_top_n = rerank_top_n
        self._retriever: HybridRetriever | None = None
        self._all_chunks: list[Chunk] = []

    def ingest(self, texts: dict[str, str]) -> None:
        """Chunk, embed, and index a dictionary of documents.

        Args:
            texts: Mapping of ``{doc_id: document_text}``.  Existing data in
                the vector store is preserved; call :meth:`reset` first to
                start fresh.

        Raises:
            ValueError: If batch exceeds maximum allowed size.
        """
        if len(texts) > _MAX_INGEST_BATCH:
            raise ValueError(
                f"Ingest batch size ({len(texts)}) exceeds maximum "
                f"({_MAX_INGEST_BATCH}). Split into smaller batches."
            )

        new_chunks: list[Chunk] = []
        for doc_id, text in texts.items():
            new_chunks.extend(self.chunker.chunk(text, doc_id))

        if not new_chunks:
            logger.info(
                "No chunks produced from %d documents — skipping indexing.", len(texts)
            )
            return

        logger.info(
            "Embedding %d chunks from %d documents...", len(new_chunks), len(texts)
        )

        # Embed in one batched API call
        chunk_texts = [c.text for c in new_chunks]
        embeddings = list(self._embed(chunk_texts))  # type: ignore[arg-type]

        self.vector_store.add(new_chunks, embeddings)
        self._all_chunks.extend(new_chunks)
        self.bm25.build(self._all_chunks)

        # Rebuild retriever with updated indexes
        embed_fn = self._embed
        self._retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_index=self.bm25,
            embed_fn=lambda q, _fn=embed_fn: _fn(q),  # type: ignore[arg-type, return-value]
            top_k_per_retriever=self._top_k_per_retriever,
            rerank_top_n=self._rerank_top_n,
        )
        logger.info("Indexing complete. Total chunks: %d", len(self._all_chunks))

    def ingest_documents(self, documents: list[Document]) -> None:
        """Chunk, embed, and index a list of loaded documents.

        This is the preferred entry point when
        :class:`~src.document_loader.DocumentLoader` is Stage 1 of the pipeline.

        Args:
            documents: Documents from :class:`~src.document_loader.DocumentLoader`.
                Each document's ``doc_id`` is used as the chunk identifier.
        """
        self.ingest({doc.doc_id: doc.text for doc in documents})

    def query(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Retrieve the most relevant chunks for *query*.

        Args:
            query: Natural language question or search string.
            top_k: Number of results to return.

        Returns:
            List of ``(chunk, score)`` pairs sorted by descending relevance.

        Raises:
            RuntimeError: If :meth:`ingest` has not been called yet.
        """
        if self._retriever is None:
            raise RuntimeError(
                "Pipeline has no indexed documents. "
                "Call .ingest() or .ingest_documents() first."
            )
        return self._retriever.retrieve(query, top_k=top_k)

    def reset(self) -> None:
        """Clear all indexed data from the pipeline."""
        self.vector_store.reset()
        self.bm25 = BM25Index()
        self._all_chunks.clear()
        self._retriever = None
        logger.info("Pipeline reset — all indexed data cleared.")
