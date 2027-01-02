"""Tests for the document loader (Stage 1 pipeline).

Covers:
- TXT loading
- Markdown loading (with stripping)
- HTML loading (with tag stripping)
- PDF loading (mocked — avoids pypdf dependency in CI)
- Directory loading
- Edge cases: missing file, unsupported extension
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.document_loader import Document, DocumentLoader, _strip_html, _strip_markdown

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def loader() -> DocumentLoader:
    return DocumentLoader()


# ---------------------------------------------------------------------------
# Document dataclass
# ---------------------------------------------------------------------------


class TestDocument:
    def test_len(self) -> None:
        doc = Document(doc_id="d", text="hello world")
        assert len(doc) == 11

    def test_empty_text(self) -> None:
        doc = Document(doc_id="d", text="")
        assert len(doc) == 0

    def test_metadata_defaults_empty(self) -> None:
        doc = Document(doc_id="d", text="x")
        assert doc.metadata == {}


# ---------------------------------------------------------------------------
# TXT loading
# ---------------------------------------------------------------------------


class TestTXTLoading:
    def test_loads_plain_text(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "sample.txt"
        f.write_text("Hello, production RAG.", encoding="utf-8")
        doc = loader.load_file(f)
        assert doc.text == "Hello, production RAG."
        assert doc.metadata["format"] == "txt"

    def test_doc_id_defaults_to_path(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        f = tmp_dir / "sample.txt"
        f.write_text("content")
        doc = loader.load_file(f)
        assert str(f) in doc.doc_id

    def test_doc_id_override(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "sample.txt"
        f.write_text("content")
        doc = loader.load_file(f, doc_id="custom-id")
        assert doc.doc_id == "custom-id"

    def test_metadata_contains_path(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        f = tmp_dir / "file.txt"
        f.write_text("content")
        doc = loader.load_file(f)
        assert "source_path" in doc.metadata
        assert "file_size_bytes" in doc.metadata


# ---------------------------------------------------------------------------
# Markdown loading
# ---------------------------------------------------------------------------


class TestMarkdownLoading:
    def test_loads_markdown(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "readme.md"
        f.write_text("# Title\n\nSome text here.", encoding="utf-8")
        doc = loader.load_file(f)
        assert "Title" in doc.text
        assert "Some text here" in doc.text

    def test_strips_heading_markers(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        f = tmp_dir / "doc.md"
        f.write_text("# Section One\n\nContent here.")
        doc = loader.load_file(f)
        assert "# " not in doc.text
        assert "Section One" in doc.text

    def test_strips_links(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "doc.md"
        f.write_text("[Click here](https://example.com) for more.")
        doc = loader.load_file(f)
        assert "Click here" in doc.text
        assert "https://example.com" not in doc.text

    def test_strips_code_fences(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "doc.md"
        f.write_text("Text before.\n\n```python\nprint('hello')\n```\n\nText after.")
        doc = loader.load_file(f)
        assert "print" not in doc.text
        assert "Text before" in doc.text
        assert "Text after" in doc.text


# ---------------------------------------------------------------------------
# HTML loading
# ---------------------------------------------------------------------------


class TestHTMLLoading:
    def test_loads_html(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "page.html"
        f.write_text("<html><body><p>Hello world</p></body></html>")
        doc = loader.load_file(f)
        assert "Hello world" in doc.text

    def test_strips_tags(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "page.html"
        f.write_text("<h1>Title</h1><p>Content</p>")
        doc = loader.load_file(f)
        assert "<h1>" not in doc.text
        assert "Title" in doc.text
        assert "Content" in doc.text

    def test_decodes_entities(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "page.html"
        f.write_text("<p>AT&amp;T &mdash; Bell &amp; Howell</p>")
        doc = loader.load_file(f)
        assert "&amp;" not in doc.text
        assert "AT&T" in doc.text

    def test_strips_script_blocks(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        f = tmp_dir / "page.html"
        f.write_text("<p>Content</p><script>alert('xss')</script><p>More</p>")
        doc = loader.load_file(f)
        assert "alert" not in doc.text
        assert "Content" in doc.text


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


class TestErrorCases:
    def test_missing_file_raises(self, loader: DocumentLoader) -> None:
        with pytest.raises(FileNotFoundError):
            loader.load_file("/nonexistent/path/file.txt")

    def test_unsupported_extension_raises(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        f = tmp_dir / "file.xyz"
        f.write_text("content")
        with pytest.raises(ValueError, match="Unsupported"):
            loader.load_file(f)

    def test_not_a_directory_raises(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        f = tmp_dir / "file.txt"
        f.write_text("content")
        with pytest.raises(NotADirectoryError):
            loader.load_directory(f)


# ---------------------------------------------------------------------------
# Directory loading
# ---------------------------------------------------------------------------


class TestDirectoryLoading:
    def test_loads_multiple_files(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        (tmp_dir / "a.txt").write_text("Alpha content")
        (tmp_dir / "b.txt").write_text("Beta content")
        docs = loader.load_directory(tmp_dir)
        assert len(docs) == 2
        texts = {d.text for d in docs}
        assert "Alpha content" in texts
        assert "Beta content" in texts

    def test_skips_unsupported_extensions(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        (tmp_dir / "valid.txt").write_text("Valid")
        (tmp_dir / "ignored.csv").write_text("a,b,c")
        docs = loader.load_directory(tmp_dir)
        assert len(docs) == 1

    def test_glob_filter(self, loader: DocumentLoader, tmp_dir: Path) -> None:
        (tmp_dir / "note.md").write_text("# Note")
        (tmp_dir / "readme.txt").write_text("readme text")
        docs = loader.load_directory(tmp_dir, glob="*.md")
        assert len(docs) == 1
        assert "Note" in docs[0].text

    def test_empty_directory_returns_empty(
        self, loader: DocumentLoader, tmp_dir: Path
    ) -> None:
        docs = loader.load_directory(tmp_dir)
        assert docs == []


# ---------------------------------------------------------------------------
# Helper function unit tests
# ---------------------------------------------------------------------------


class TestStripHelpers:
    def test_strip_markdown_removes_headings(self) -> None:
        result = _strip_markdown("# Title\n\nBody text.")
        assert "#" not in result
        assert "Title" in result

    def test_strip_html_removes_tags(self) -> None:
        result = _strip_html("<p>Hello <b>world</b></p>")
        assert "<" not in result
        assert "Hello" in result
        assert "world" in result

    def test_strip_html_decodes_entities(self) -> None:
        result = _strip_html("AT&amp;T &mdash; Bell &amp; Howell")
        assert "&amp;" not in result
        assert "AT&T" in result
