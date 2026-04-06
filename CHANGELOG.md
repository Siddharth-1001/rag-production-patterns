# Changelog

All notable changes to this project are documented here.

Format: [Semantic Versioning](https://semver.org/) — `MAJOR.MINOR.PATCH`.
Each entry under `[Unreleased]` is moved to a versioned section on release.

---

## [Unreleased]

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
