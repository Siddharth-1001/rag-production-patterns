# rag-production-patterns

> A reference implementation of RAG — built the way real systems work, not the way tutorials show.

[![CI](https://github.com/siddharthbhalsod/rag-production-patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/siddharthbhalsod/rag-production-patterns/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typed-PEP%20561-brightgreen)](https://peps.python.org/pep-0561/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## Why This Exists

Every RAG tutorial shows a happy path. This project shows **what breaks in production** — and how to fix it.

The repo documents **real failure modes** (8 catalog entries), provides **reproducible benchmarks**, and implements a **production-grade retrieval pipeline** you can actually learn from.

**Zero framework dependency** — no LangChain, no LlamaIndex. Every component is implemented from scratch with clean interfaces, full type annotations, and Google-style docstrings.

---

## Features

| Feature | Description |
|---------|-------------|
| 🔪 **3 Chunking Strategies** | Fixed, Recursive, Semantic — all swappable via `BaseChunker` |
| 🔍 **Hybrid Retrieval** | BM25 (sparse) + Vector (dense) + RRF fusion + cross-encoder re-ranking |
| 📊 **RAGAS Evaluation** | Faithfulness, relevancy, precision, recall — automated |
| 📋 **8 Failure Catalog Entries** | Documented real-world failure modes with regression tests |
| 🏗️ **5 ADRs** | Every architectural decision documented and reasoned |
| 🔒 **Security Guardrails** | Input size limits, API key management, dependency scanning |
| 🧪 **100+ Tests** | 80%+ coverage enforced in CI |
| 📦 **PEP 561 Typed** | Full type annotations with `py.typed` marker |

---

## Architecture

```
Raw Documents (TXT, MD, HTML, PDF)
         │
         ▼
┌─────────────────┐
│  Document Loader │  load + normalise
└────────┬────────┘
         │ List[Document]
         ▼
┌─────────────────┐
│    Chunking      │  fixed / recursive / semantic
└────────┬────────┘
         │ List[Chunk]
         ▼
┌─────────────┐     ┌─────────────┐
│ Vector Store│     │  BM25 Index │
│ (ChromaDB / │     │ (rank_bm25) │
│   FAISS)    │     └──────┬──────┘
└──────┬──────┘            │
       │    dense          │ sparse
       └────────┬──────────┘
                │ RRF Fusion
                ▼
       ┌────────────────┐
       │ Cross-Encoder  │  configurable model
       │   Re-ranker    │
       └───────┬────────┘
               │ ranked results
               ▼
       ┌───────────────┐
       │ RAGAS Eval    │  faithfulness / relevancy /
       │   Harness     │  precision / recall
       └───────────────┘
```

---

## Quickstart

### Installation

```bash
# Clone
git clone https://github.com/siddharthbhalsod/rag-production-patterns.git
cd rag-production-patterns

# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install (choose one)
pip install -e '.[dev]'       # development (with test/lint tools)
pip install -e '.[pdf]'       # with PDF support
pip install -e '.[dev,pdf]'   # everything

# Configure API key
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY
```

### Run Tests (No API Key Needed)

```bash
pytest tests/ -v
```

### Try the Pipeline

```python
from dotenv import load_dotenv; load_dotenv()
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest({'doc-1': 'The Transformer architecture introduced self-attention in 2017.'})
results = pipeline.query('What did the Transformer introduce?', top_k=3)
for chunk, score in results:
    print(f'[{score:.3f}] {chunk.text[:100]}')
```

### Try Without API Key (BM25 Only)

```python
from src.chunking import RecursiveChunker
from src.retrieval.bm25 import BM25Index

chunker = RecursiveChunker(chunk_size=200, overlap=20)
chunks = chunker.chunk("Your document text here...", doc_id="doc-1")

bm25 = BM25Index()
bm25.build(chunks)
results = bm25.query("your search query", top_k=5)
```

---

## Chunking Strategies

| Strategy | Algorithm | Key Params | Primary Failure Mode |
|----------|-----------|-----------|----------------------|
| `FixedChunker` | Token-count windows | `chunk_size`, `overlap` | Severs semantic units mid-sentence ([FC-001](failure_catalog/001_chunk_boundary_hallucination.md)) |
| `RecursiveChunker` | Hierarchical separators | `chunk_size`, `overlap` | Breaks code blocks at wrong delimiter |
| `SemanticChunker` | Cosine similarity drops | `threshold`, `min_chunk_size` | Over-splits noisy / short text |

```python
from src.chunking import FixedChunker, RecursiveChunker, SemanticChunker

# Token-based (fastest, simplest)
chunker = FixedChunker(chunk_size=512, overlap=64)

# Sentence-boundary aware
chunker = RecursiveChunker(chunk_size=1000, overlap=100)

# Topic-boundary aware (requires embeddings)
chunker = SemanticChunker(threshold=0.5, min_chunk_size=200)

chunks = chunker.chunk(text, doc_id="my-doc")
```

---

## Retrieval

```python
from src.retrieval import BM25Index, ChromaVectorStore, HybridRetriever

store = ChromaVectorStore()
store.add(chunks, embeddings)

bm25 = BM25Index()
bm25.build(chunks)

retriever = HybridRetriever(
    vector_store=store,
    bm25_index=bm25,
    embed_fn=my_embed_fn,
    rerank_top_n=20,
    reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",  # configurable
)
results = retriever.retrieve("your query", top_k=5)
```

---

## Evaluation

```python
from src.evaluation import RAGASHarness, EvalSample

harness = RAGASHarness()
report = harness.evaluate([
    EvalSample(
        question="What is self-attention?",
        answer="...",
        contexts=["..."],
        ground_truth="...",
    )
])
print(report)
```

---

## Failure Catalog

Real production failure modes, documented with root cause, reproduction, and fixes.

| ID | Title | Severity |
|----|-------|----------|
| [FC-001](failure_catalog/001_chunk_boundary_hallucination.md) | Chunk Boundary Hallucination | Critical |
| [FC-002](failure_catalog/002_bm25_cold_start.md) | BM25 Cold-Start Crash | Medium |
| [FC-002b](failure_catalog/002_semantic_drift_long_documents.md) | Semantic Drift in Long Documents | Medium |
| [FC-003](failure_catalog/003_bm25_vocabulary_mismatch.md) | BM25 Vocabulary Mismatch | Medium |
| [FC-004](failure_catalog/004_reranker_latency_spike.md) | Reranker Latency Spike | High |
| [FC-005](failure_catalog/005_context_window_overflow.md) | Context Window Overflow | High |
| [FC-006](failure_catalog/006_embedding_model_version_drift.md) | Embedding Model Version Drift | Medium |
| [FC-007](failure_catalog/007_ragas_llm_judge_bias.md) | RAGAS LLM Judge Bias | Medium |
| [FC-008](failure_catalog/008_stale_index_after_updates.md) | Stale Index After Updates | High |

---

## Failure Lab

Five small, deliberately broken RAG projects to diagnose and repair, with hidden questions that check your repair. No API key needed. See [failure_lab/README.md](failure_lab/README.md).

---

## Benchmarks

```bash
python benchmarks/chunking_comparison.py
```

Measures Recall@5 on 100 SQuAD questions (seed=42, OpenAI text-embedding-3-small).
See [benchmarks/README.md](benchmarks/README.md) for full instructions.

---

## Architecture Decision Records

| ADR | Decision |
|-----|----------|
| [ADR-001](docs/adr/001_vector_store_choice.md) | Vector store: ChromaDB (default) + FAISS (benchmark) |
| [ADR-002](docs/adr/002_embedding_model_choice.md) | Embedding model: text-embedding-3-small |
| [ADR-003](docs/adr/003_ragas_version_pinning.md) | RAGAS pinned to >=0.1.0,<0.2.0 |
| [ADR-004](docs/adr/004_reranker_budget.md) | Re-ranker latency budget: 200ms @ top-20 |
| [ADR-005](docs/adr/005_benchmark_dataset_licensing.md) | Benchmark dataset: SQuAD v2 (CC BY-SA 4.0) |

---

## Project Structure

```
rag-production-patterns/
├── src/                          # Source code
│   ├── base.py                   # Chunk, BaseChunker (shared contracts)
│   ├── document_loader.py        # Stage 1: load files → Document
│   ├── chunking/                 # Stage 2: split → Chunk
│   │   ├── fixed.py              # Token-count windows
│   │   ├── recursive.py          # Hierarchical separators
│   │   └── semantic.py           # Cosine similarity boundaries
│   ├── retrieval/                # Stage 3–4: index + retrieve
│   │   ├── vector_store.py       # ChromaDB + FAISS adapters
│   │   ├── bm25.py               # BM25 sparse retrieval
│   │   └── reranker.py           # RRF fusion + cross-encoder
│   ├── evaluation/               # Stage 5: RAGAS harness
│   │   └── harness.py
│   └── pipeline.py               # End-to-end orchestration
├── tests/                        # 100+ tests
├── benchmarks/                   # Reproducible SQuAD benchmarks
├── failure_catalog/              # 8 documented failure modes
├── docs/                         # ADRs, specs, templates
│   └── adr/                      # Architecture Decision Records
├── notebooks/                    # Quickstart Jupyter notebook
├── .github/workflows/ci.yml     # CI: Python 3.10–3.13
├── SECURITY.md                   # Vulnerability reporting policy
├── CONTRIBUTING.md               # Contribution guide
└── pyproject.toml                # Project configuration
```

---

## Security

See [SECURITY.md](SECURITY.md) for vulnerability reporting and security best practices.

**Built-in guardrails:**
- Maximum file size: 50 MB per file
- Maximum ingest batch: 10,000 documents per call
- Maximum text length (semantic chunker): 10 MB per document
- API keys managed via `.env` (gitignored)
- `bandit` security scanning in CI

---

## Tech Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Language | Python 3.10+ | Broad compatibility, typed |
| Vector store | ChromaDB + FAISS | Zero-infra + high-throughput ([ADR-001](docs/adr/001_vector_store_choice.md)) |
| BM25 | rank_bm25 | Battle-tested sparse retrieval |
| Embeddings | OpenAI text-embedding-3-small | Best cost/quality ratio ([ADR-002](docs/adr/002_embedding_model_choice.md)) |
| Re-ranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Configurable, <200ms budget ([ADR-004](docs/adr/004_reranker_budget.md)) |
| Evaluation | ragas ≥0.1,<0.2 | Pinned for reproducibility ([ADR-003](docs/adr/003_ragas_version_pinning.md)) |
| CI | GitHub Actions | Python 3.10–3.13 matrix |

---

## Contributing

Read the [Contribution Guide](CONTRIBUTING.md) before opening a PR.

**Conventions:** Conventional Commits · Black formatting · isort · type annotations · Google docstrings · open an issue first.

The most valuable contribution is a new failure catalog entry. If you've seen something break in production RAG, document it.

---

## License

MIT — see [LICENSE](LICENSE).
