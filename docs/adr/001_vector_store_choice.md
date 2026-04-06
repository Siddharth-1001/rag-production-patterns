# ADR-001: Vector Store Choice — ChromaDB (default) + FAISS (benchmark)

**Status:** Accepted  
**Date:** 2025  
**Deciders:** Project maintainers

---

## Context

The retrieval pipeline needs a vector store for dense similarity search.
Key requirements:
- Zero external infrastructure for demos and CI.
- Sufficient throughput for benchmarks on a laptop/standard CI runner.
- Clear swap-out path for managed cloud vector DBs (Pinecone, Weaviate, Qdrant).

## Decision

**Default: ChromaDB (ephemeral in-memory)**  
**Benchmark: FAISS (flat L2 index)**

Both are exposed via the `VectorStore` abstract interface in
`src/retrieval/vector_store.py`, making them interchangeable without changes
to the retrieval or pipeline code.

## Options Considered

| Option | Pros | Cons |
|--------|------|------|
| ChromaDB | No infra, persistent mode optional, simple API | Slower than FAISS at scale |
| FAISS | Fastest local search, battle-tested at Meta | No metadata storage, index not persistent by default |
| Pinecone | Managed, scalable | API key required, cost at scale, CI unfriendly |
| Weaviate | GraphQL API, rich filtering | Requires Docker for local dev |
| Qdrant | Fast, filtering, on-disk | Requires Docker for local dev |

## Rationale

- **ChromaDB** removes the "you need to run Docker" barrier for contributors
  and CI pipelines.  This matters for a reference project where the goal is
  reproducibility with zero friction.
- **FAISS** is used in benchmarks because it removes ChromaDB overhead and
  measures pure retrieval quality, not infrastructure latency.
- Managed DBs (Pinecone, Weaviate, Qdrant) are deferred to v2.  The
  `VectorStore` interface already defines the contract — adding a new adapter
  is a one-file change.

## Consequences

- All benchmark results use FAISS; production integration examples use ChromaDB.
- A `FAISSVectorStore` is not persistent by default — benchmarks must rebuild
  the index from scratch each run (intentional for reproducibility).
- Adding a Pinecone or Qdrant adapter requires only implementing the
  `VectorStore` ABC without touching retrieval or pipeline code.
