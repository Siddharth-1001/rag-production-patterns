# Changelog

All notable changes to this project are documented here.

Format: [Semantic Versioning](https://semver.org/) — `MAJOR.MINOR.PATCH`.
Each entry under `[Unreleased]` is moved to a versioned section on release.

---

## [Unreleased]

### Added
- `failure_lab/`: five broken RAG projects with hidden questions, working repairs and a measured comparison of a diagnosis skill against a plain request
- Tests for the end-to-end pipeline and the RAGAS harness

### Fixed
- CI now watches `master`, the default branch. It watched `main` before, so it never ran
- `RAGASHarness.evaluate` crashed while averaging scores, because the result also holds text columns
- A fresh install could not import `ragas`, because the newest `pyarrow` needs a newer `numpy` than `ragas` 0.1 allows

## [1.1.0] — 2026-04-06

### Added
- `SECURITY.md` — Vulnerability reporting policy and security best practices
- `CONTRIBUTING.md` — Comprehensive contribution guide in Markdown (replaces .docx)
- `src/py.typed` — PEP 561 typed marker for downstream type checking
- `notebooks/quickstart.ipynb` — Interactive quickstart Jupyter notebook
- `docs/01_project_charter.md` — Project charter (Markdown, replaces .docx)
- `docs/02_technical_spec.md` — Technical specification (Markdown, replaces .docx)
- Input validation guardrails: max file size (50 MB), max ingest batch (10,000), max text length (10 MB)
- Structured logging throughout all modules (`logging.getLogger(__name__)`)
- `bandit` and `safety` to dev dependencies for security scanning
- Security scanning step in CI workflow
- Python 3.13 to CI matrix
- `pypdf` as optional dependency (`pip install rag-production-patterns[pdf]`)
- PyPI classifiers and project URLs to `pyproject.toml`
- `ruff` lint configuration with security rules in `pyproject.toml`
- Configurable `reranker_model` parameter on `HybridRetriever`

### Changed
- **BREAKING**: Bumped version to 1.1.0
- Fixed deprecated `setuptools.backends.legacy:build` → `setuptools.build_meta`
- Pinned `ragas>=0.1.0,<0.2.0` per ADR-003 (was unpinned `>=0.1.0`)
- Tightened all dependency version bounds with upper caps
- Replaced `assert self._bm25 is not None` with explicit `RuntimeError` in `bm25.py`
- Fixed semantic chunker character offset bug (text.find() matching wrong occurrence)
- Fixed single-sentence offset calculation in semantic chunker (was called twice)
- Improved type hints in `pipeline.py` (reduced `# type: ignore` usage)
- Improved error message in `pipeline.query()` to suggest `.ingest()` or `.ingest_documents()`
- Document loader now logs warnings for skipped files instead of silent `except: continue`
- Document loader validates file size before reading

### Removed
- Binary `.docx` files from `docs/` (converted to Markdown)

### Fixed
- `pyproject.toml` build backend was set to non-existent `setuptools.backends.legacy:build`
- Silent exception swallowing in `DocumentLoader.load_directory()`
- Duplicate `text.find()` call in semantic chunker single-sentence path
- Character offset tracking in semantic chunker could match wrong occurrence for repeated sentences

---

## [1.0.0] — 2025

### Added
- `src/document_loader.py` — Stage 1 pipeline: load PDF, Markdown, TXT, HTML into `Document` objects
- `src/chunking/fixed.py` — `FixedChunker` with token-count windows (tiktoken)
- `src/chunking/recursive.py` — `RecursiveChunker` with hierarchical separator splits
- `src/chunking/semantic.py` — `SemanticChunker` with cosine similarity boundary detection
- `src/retrieval/bm25.py` — `BM25Index` with cold-start guard
- `src/retrieval/vector_store.py` — `ChromaVectorStore` and `FAISSVectorStore` adapters
- `src/retrieval/reranker.py` — RRF fusion + cross-encoder re-ranking (`HybridRetriever`)
- `src/evaluation/harness.py` — `RAGASHarness` wrapping faithfulness, answer_relevancy, context_precision, context_recall
- `src/pipeline.py` — End-to-end `RAGPipeline` orchestration
- `benchmarks/chunking_comparison.py` — Reproducible SQuAD Recall@5 benchmark
- `benchmarks/README.md` — Benchmark instructions and reproducibility standards
- Failure catalog: FC-001 through FC-008 (8 documented production failure modes)
- ADRs: ADR-001 through ADR-005 (all required architecture decisions)
- `docs/failure_catalog_template.md` — Contributor template for new catalog entries
- `tests/test_chunking.py` — 41 chunking tests (≥90% coverage per strategy)
- `tests/test_retrieval.py` — 35 retrieval tests
- `tests/failure_catalog/` — Regression tests for failure catalog entries
- GitHub Actions CI matrix (Python 3.10, 3.11, 3.12)
- Pre-commit hooks (Black, isort, ruff)

---

## How to Update This File

Every PR must add a one-line entry under `[Unreleased]` in the appropriate
section (`Added`, `Changed`, `Fixed`, `Removed`, `Deprecated`).

```markdown
### Added
- `src/chunking/hybrid.py` — New HybridChunker strategy (feat/hybrid-chunker, @contributor)

### Fixed
- Fixed BM25 zero-score on single-document corpus (fix/bm25-single-doc, @contributor)
```
