# Contributing to rag-production-patterns

Thank you for considering a contribution! This project thrives on community knowledge about what breaks in production RAG systems.

## Table of Contents

- [Quick Start](#quick-start)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Submitting a PR](#submitting-a-pr)
- [Code Standards](#code-standards)
- [Adding a Failure Catalog Entry](#adding-a-failure-catalog-entry)
- [Adding an ADR](#adding-an-adr)
- [Running Benchmarks](#running-benchmarks)

---

## Quick Start

1. **Open an issue first** — describe what you want to change and why
2. **Fork and clone** the repository
3. **Create a branch** from `master` using conventional naming: `feat/...`, `fix/...`, `docs/...`
4. **Make your changes** with tests
5. **Open a PR** against `master`

---

## Development Setup

```bash
# Clone your fork
git clone https://github.com/<your-handle>/rag-production-patterns.git
cd rag-production-patterns

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install with dev dependencies
pip install -e '.[dev]'

# Install pre-commit hooks
pre-commit install

# Copy environment file
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY (required for some tests)

# Verify setup
pytest tests/ -v
```

---

## Making Changes

### Branch Naming

| Type | Pattern | Example |
|------|---------|---------|
| Feature | `feat/<description>` | `feat/add-qdrant-adapter` |
| Bug fix | `fix/<description>` | `fix/bm25-single-doc-crash` |
| Documentation | `docs/<description>` | `docs/add-deployment-guide` |
| Failure catalog | `catalog/<fc-id>` | `catalog/fc-009-token-limit` |

### Commit Messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add Qdrant vector store adapter
fix: prevent BM25 crash on single-document corpus
docs: add deployment guide for AWS Lambda
test: add regression test for FC-009
```

---

## Submitting a PR

### PR Checklist

- [ ] Branch is up-to-date with `master`
- [ ] All tests pass (`pytest tests/ -v`)
- [ ] Linters pass (`ruff check src/ tests/` and `black --check src/ tests/`)
- [ ] New code has type annotations
- [ ] New public APIs have Google-style docstrings
- [ ] CHANGELOG.md updated under `[Unreleased]`
- [ ] If adding a dependency: documented in pyproject.toml with version bounds

### What Makes a Good PR

- **Focused**: One logical change per PR
- **Tested**: New behavior has tests; bug fixes have regression tests
- **Documented**: Docstrings, CHANGELOG entry, ADR if architectural

---

## Code Standards

| Tool | Purpose | Config |
|------|---------|--------|
| **Black** | Code formatting | `pyproject.toml` (line-length=88) |
| **isort** | Import ordering | `pyproject.toml` (profile="black") |
| **Ruff** | Linting | `pyproject.toml` |
| **mypy** | Type checking | `pyproject.toml` (strict=true) |
| **pytest** | Testing | `pyproject.toml` (cov≥80%) |

### Style Guide

- **Type annotations** on all public functions
- **Google-style docstrings** with Args/Returns/Raises sections
- **No bare `except`** — always catch specific exceptions
- **No `assert` for runtime guards** — use explicit `if/raise`
- **Logging over print** — use `logging.getLogger(__name__)`

---

## Adding a Failure Catalog Entry

Failure catalog entries document real production failure modes. This is the most valuable contribution you can make.

1. Copy the template: `docs/failure_catalog_template.md`
2. Create `failure_catalog/NNN_<descriptive_name>.md`
3. Fill in all sections: What Breaks, Root Cause, Reproduction, Detection, Fix
4. Add a regression test in `tests/failure_catalog/test_failure_catalog.py`
5. Update the table in README.md

**Numbering**: Use the next available FC-NNN number (check existing entries).

---

## Adding an ADR

Architecture Decision Records document significant design choices.

1. Create `docs/adr/NNN_<decision_name>.md`
2. Follow the format: Status, Date, Context, Decision, Alternatives, Rationale, Consequences
3. Link from README.md

---

## Running Benchmarks

```bash
# Standard benchmark (requires OPENAI_API_KEY)
python benchmarks/chunking_comparison.py

# Tests only (no API key needed for unit tests)
pytest tests/ -v
```

See `benchmarks/README.md` for full instructions and reproducibility requirements.

---

## Questions?

- Open a [Discussion](https://github.com/siddharthbhalsod/rag-production-patterns/discussions) for questions
- Open an [Issue](https://github.com/siddharthbhalsod/rag-production-patterns/issues) for bugs or feature requests
- See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards
