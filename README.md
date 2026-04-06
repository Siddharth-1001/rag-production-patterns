# rag-production-patterns

> A reference implementation of RAG — built the way real systems work, not the way tutorials show.

[![CI](https://github.com/your-handle/rag-production-patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/your-handle/rag-production-patterns/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why this exists

Every RAG tutorial shows a happy path. This project shows what breaks in production — and how to fix it.

The repo documents **real failure modes**, provides **reproducible benchmarks**, and implements a **production-grade retrieval pipeline** you can actually learn from.

---

## Architecture

```
Raw Documents
     │
     ▼
┌─────────────┐
│  Chunking   │  fixed / recursive / semantic
└──────┬──────┘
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
       │ Cross-Encoder  │  ms-marco-MiniLM-L-6-v2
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

```bash
# 1. Clone and set up environment
git clone https://github.com/your-handle/rag-production-patterns.git
cd rag-production-patterns
python -m venv .venv && source .venv/bin/activate

# 2. Install
pip install -e '.[dev]'

# 3. Configure API key
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY

# 4. Run tests
pytest tests/ -v

# 5. Run the pipeline
python -c "
from dotenv import load_dotenv; load_dotenv()
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest({'doc-1': 'The Transformer architecture introduced self-attention in 2017.'})
results = pipeline.query('What did the Transformer replace?', top_k=3)
for chunk, score in results:
    print(f'[{score:.3f}] {chunk.text[:100]}')
"
```

---

## Chunking Strategies

| Strategy | Algorithm | Key Params | Primary Failure Mode |
|----------|-----------|-----------|----------------------|
| `FixedChunker` | Token-count windows | `chunk_size`, `overlap` | Severs semantic units mid-sentence |
| `RecursiveChunker` | Hierarchical separators | `chunk_size`, `overlap` | Breaks code blocks at wrong delimiter |
| `SemanticChunker` | Cosine similarity drops | `threshold`, `min_chunk_size` | Over-splits noisy / short text |

```python
from src.chunking import FixedChunker, RecursiveChunker, SemanticChunker

chunker = FixedChunker(chunk_size=512, overlap=64)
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

| ID | Title | Severity |
|----|-------|----------|
| [FC-001](failure_catalog/001_chunk_boundary_hallucination.md) | Chunk Boundary Hallucination | High |
| [FC-002](failure_catalog/002_bm25_cold_start.md) | BM25 Cold-Start Crash | Medium |

---

## Benchmarks

```bash
python benchmarks/chunking_comparison.py
```

Measures Recall@5 on 100 SQuAD questions (seed=42, OpenAI text-embedding-3-small).

---

## Architecture Decision Records

- [ADR-001: Vector store choice](docs/adr/001_vector_store_choice.md)
- [ADR-002: Re-ranker model](docs/adr/002_reranker_model.md)

---

## Contributing

Read the [Contribution Guide](docs/03_contribution_guide.docx) before opening a PR.

Conventions: Conventional Commits · Black formatting · isort · type annotations · Google docstrings · open an issue first.

---

## Tech Stack

| Layer | Choice |
|-------|--------|
| Language | Python 3.10+ |
| Vector store | ChromaDB + FAISS |
| BM25 | rank_bm25 |
| Embeddings | OpenAI text-embedding-3-small |
| Re-ranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Evaluation | ragas ≥ 0.1 |
| CI | GitHub Actions |

---

MIT License
