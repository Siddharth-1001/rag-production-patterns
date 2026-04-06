"""rag-production-patterns — Production-grade RAG reference implementation."""

from src.base import BaseChunker, Chunk
from src.document_loader import Document, DocumentLoader

__all__ = ["BaseChunker", "Chunk", "Document", "DocumentLoader"]
__version__ = "1.1.0"
