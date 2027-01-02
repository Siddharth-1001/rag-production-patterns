"""Document loader — Stage 1 of the RAG pipeline.

Loads raw files (PDF, Markdown, plain text, HTML) and normalises them into
:class:`Document` objects that the chunking stage can process uniformly.

Supported formats:
- ``.txt`` — plain text (UTF-8)
- ``.md`` — Markdown (stripped to plain text)
- ``.html`` / ``.htm`` — HTML (tag-stripped)
- ``.pdf`` — PDF text extraction (requires ``pypdf``, install with
  ``pip install rag-production-patterns[pdf]``)

Example::

    loader = DocumentLoader()
    docs = loader.load_file("path/to/report.pdf")
    # or load a directory
    docs = loader.load_directory("path/to/docs/", glob="**/*.md")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Maximum file size to load (50 MB) — prevents accidental memory exhaustion
_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


@dataclass
class Document:
    """A normalised document ready for chunking.

    Attributes:
        doc_id: Unique identifier (typically the file path or a supplied ID).
        text: Plain text content of the document.
        metadata: Source-specific metadata (file path, page count, format, etc.).
    """

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)


class DocumentLoader:
    """Loads files from disk and normalises them into :class:`Document` objects.

    Example::

        loader = DocumentLoader()
        doc = loader.load_file("README.md")
        docs = loader.load_directory("docs/", glob="**/*.txt")
    """

    _SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf"}

    def load_file(self, path: str | Path, doc_id: str | None = None) -> Document:
        """Load a single file into a :class:`Document`.

        Args:
            path: Path to the file. Must exist and have a supported extension.
            doc_id: Optional override for the document ID. Defaults to the
                file path string.

        Returns:
            A :class:`Document` with normalised plain text.

        Raises:
            FileNotFoundError: If *path* does not exist.
            ValueError: If the file extension is not supported.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self._SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: {sorted(self._SUPPORTED_EXTENSIONS)}"
            )

        doc_id = doc_id or str(path)
        file_size = path.stat().st_size
        if file_size > _MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File {path} ({file_size:,} bytes) exceeds maximum allowed "
                f"size ({_MAX_FILE_SIZE_BYTES:,} bytes)."
            )

        text, extra_metadata = self._extract_text(path, ext)

        return Document(
            doc_id=doc_id,
            text=text,
            metadata={
                "source_path": str(path),
                "format": ext.lstrip("."),
                "file_size_bytes": path.stat().st_size,
                **extra_metadata,
            },
        )

    def load_directory(
        self,
        directory: str | Path,
        glob: str = "**/*",
        doc_id_prefix: str = "",
    ) -> list[Document]:
        """Load all supported files from *directory* matching *glob*.

        Args:
            directory: Path to the directory to scan.
            glob: Glob pattern relative to *directory*. Default ``"**/*"``
                matches all files recursively.
            doc_id_prefix: Optional prefix prepended to each document ID.

        Returns:
            List of :class:`Document` objects, one per matched file.
            Files with unsupported extensions are silently skipped.

        Raises:
            NotADirectoryError: If *directory* is not a directory.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        documents: list[Document] = []
        for file_path in sorted(directory.glob(glob)):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in self._SUPPORTED_EXTENSIONS:
                continue
            doc_id = f"{doc_id_prefix}{file_path}"
            try:
                documents.append(self.load_file(file_path, doc_id=doc_id))
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable file %s: %s: %s",
                    file_path,
                    type(exc).__name__,
                    exc,
                )
                continue

        return documents

    # ------------------------------------------------------------------
    # Internal extraction helpers
    # ------------------------------------------------------------------

    def _extract_text(self, path: Path, ext: str) -> tuple[str, dict[str, Any]]:
        """Dispatch to the appropriate extractor based on *ext*.

        Args:
            path: File path.
            ext: Lowercase file extension including the dot.

        Returns:
            Tuple of ``(plain_text, extra_metadata)``.
        """
        if ext == ".pdf":
            return self._extract_pdf(path)
        elif ext in {".html", ".htm"}:
            return self._extract_html(path)
        else:
            return self._extract_text_file(path), {}

    def _extract_text_file(self, path: Path) -> str:
        """Read a plain text or Markdown file.

        For Markdown, strips fenced code block syntax markers and link syntax
        so that the plain text is cleaner for embedding.

        Args:
            path: Path to the file.

        Returns:
            Plain text content.
        """
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".md":
            raw = _strip_markdown(raw)
        return raw.strip()

    def _extract_html(self, path: Path) -> tuple[str, dict[str, Any]]:
        """Strip HTML tags and decode entities.

        Falls back to a simple regex-based stripper if ``html.parser``
        produces empty output.

        Args:
            path: Path to the HTML file.

        Returns:
            Tuple of ``(plain_text, metadata)``.
        """
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = _strip_html(raw)
        return text.strip(), {"original_length_chars": len(raw)}

    def _extract_pdf(self, path: Path) -> tuple[str, dict[str, Any]]:
        """Extract text from a PDF using ``pypdf``.

        Args:
            path: Path to the PDF file.

        Returns:
            Tuple of ``(plain_text, metadata)`` including page count.

        Raises:
            ImportError: If ``pypdf`` is not installed.
        """
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "pypdf is required to load PDF files. "
                "Install with: pip install pypdf"
            ) from exc

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        return text, {"page_count": len(reader.pages)}


# ---------------------------------------------------------------------------
# Text cleaning helpers
# ---------------------------------------------------------------------------


def _strip_markdown(text: str) -> str:
    """Remove common Markdown syntax, leaving readable plain text.

    Args:
        text: Raw Markdown string.

    Returns:
        Plain text with headings, links, and code fences stripped.
    """
    # Remove fenced code blocks
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]+`", "", text)
    # Remove headings markers
    text = re.sub(r"^#+\s+", "", text, flags=re.MULTILINE)
    # Remove link syntax [text](url) → text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove image syntax
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    # Remove bold/italic markers
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
    # Remove horizontal rules
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    # Collapse excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _strip_html(text: str) -> str:
    """Remove HTML tags and decode common entities.

    Args:
        text: Raw HTML string.

    Returns:
        Plain text.
    """
    # Use html.unescape for entities
    import html

    text = html.unescape(text)
    # Remove <script> and <style> blocks
    text = re.sub(
        r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE
    )
    # Remove all remaining tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()
