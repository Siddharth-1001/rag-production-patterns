# Technical Specification

## System Architecture

```
Raw Documents (TXT, MD, HTML, PDF)
         │
         ▼
┌─────────────────┐
│ Document Loader  │  Stage 1: Load + normalise
│ (document_loader)│
└────────┬────────┘
         │ List[Document]
         ▼
┌─────────────────┐
│    Chunking      │  Stage 2: Split into retrieval units
│ (fixed/recursive │
│  /semantic)      │
└────────┬────────┘
         │ List[Chunk]
         ▼
┌─────────────────┐     ┌──────────────┐
│  Vector Store    │     │  BM25 Index  │  Stage 3: Index
│ (ChromaDB/FAISS) │     │ (rank_bm25)  │
└────────┬────────┘     └──────┬───────┘
         │   dense              │ sparse
         └──────────┬───────────┘
                    │ RRF Fusion
                    ▼
          ┌──────────────────┐
          │  Cross-Encoder   │  Stage 4: Re-rank
          │   Re-ranker      │
          └────────┬─────────┘
                   │ ranked results
                   ▼
          ┌──────────────────┐
          │   RAGAS Eval     │  Stage 5: Evaluate
          │    Harness       │
          └──────────────────┘
```

## Component Contracts

### BaseChunker (Abstract)

All chunking strategies implement `BaseChunker.chunk(text, doc_id) -> list[Chunk]`.
This makes them swappable without changes to downstream code.

### VectorStore (Abstract)

All vector stores implement:
- `add(chunks, embeddings)` — store vectors
- `query(embedding, top_k)` — retrieve nearest neighbours
- `reset()` — clear all data

### HybridRetriever

Combines dense + sparse retrieval:
1. Dense retrieval via VectorStore
2. Sparse retrieval via BM25Index
3. RRF fusion (k=60)
4. Cross-encoder re-ranking (configurable model)

## Data Flow

| Stage | Input | Output | Module |
|-------|-------|--------|--------|
| 1. Load | File paths | `list[Document]` | `document_loader.py` |
| 2. Chunk | `Document.text` | `list[Chunk]` | `chunking/*.py` |
| 3. Index | `list[Chunk]` + embeddings | Vector store + BM25 index | `retrieval/*.py` |
| 4. Retrieve | Query string | `list[(Chunk, score)]` | `retrieval/reranker.py` |
| 5. Evaluate | Samples | `EvalReport` | `evaluation/harness.py` |

## Security Guardrails

| Guardrail | Limit | Purpose |
|-----------|-------|---------|
| Max file size | 50 MB | Prevent memory exhaustion |
| Max ingest batch | 10,000 docs | Prevent API abuse |
| Max text length (semantic) | 10 MB | Prevent embedding API abuse |
| No hardcoded API keys | Enforced via .env pattern | Prevent key leakage |

## Dependencies

See `pyproject.toml` for the full list. Key decisions documented in ADRs:
- ADR-001: Vector store choice (ChromaDB + FAISS)
- ADR-002: Embedding model (text-embedding-3-small)
- ADR-003: RAGAS version pinning
- ADR-004: Re-ranker budget
- ADR-005: Benchmark dataset licensing
