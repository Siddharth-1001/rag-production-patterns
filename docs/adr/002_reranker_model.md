# ADR-002: Re-Ranker Model — cross-encoder/ms-marco-MiniLM-L-6-v2

**Status:** Accepted (pending latency benchmarks — see open question below)  
**Date:** 2025  
**Deciders:** Project maintainers

---

## Context

After Reciprocal Rank Fusion (RRF) merges the dense and sparse ranked lists,
the top-N candidates (default 20) are passed to a cross-encoder re-ranker.
The cross-encoder sees the full (query, chunk) pair and produces a more
accurate relevance score than either bi-encoder or BM25 alone.

Key constraints:
- Must run locally with no API key (to avoid costs in CI).
- Must be open-source and freely redistributable.
- Should produce meaningful quality improvement over RRF alone.

## Decision

Use `cross-encoder/ms-marco-MiniLM-L-6-v2` from the `sentence-transformers`
library.

## Options Considered

| Model | MRR@10 (MS-MARCO) | Latency (20 pairs, CPU) | Size |
|-------|------------------|------------------------|------|
| `ms-marco-MiniLM-L-6-v2` | 0.325 | ~150ms | 67MB |
| `ms-marco-MiniLM-L-12-v2` | 0.334 | ~280ms | 127MB |
| `ms-marco-electra-base` | 0.347 | ~800ms | 440MB |
| OpenAI `rerank-v1` (Cohere) | Best | API latency + cost | N/A |

Latency measured on MacBook Pro M2, batch of 20 pairs.

## Rationale

- **MRR@10 of 0.325** is a meaningful uplift over BM25-only retrieval
  (MRR@10 ~0.185) and pure dense retrieval (~0.28 with text-embedding-3-small).
- **~150ms latency for 20 candidates** is acceptable for most production use
  cases where re-ranking is applied only to a small candidate set.
- **67MB** fits comfortably in CI runners and laptop environments.
- The model is freely available on HuggingFace Hub with no license restrictions
  for open-source use.

## Open Question (ADR Required Before Freeze)

The trade-off between re-ranking all 20 candidates vs. only the top-K has not
been benchmarked.  Hypothesis: re-ranking top-5 gives 80% of the quality
improvement at 25% of the latency cost.

**Action:** Benchmark `rerank_top_n` ∈ {5, 10, 20} against MS-MARCO Recall@5
before v1 release.  Update this ADR with results.

## Consequences

- `sentence-transformers` is a required dependency.  First run downloads the
  model (~67MB) from HuggingFace Hub.
- The re-ranker is pluggable via `HybridRetriever(rerank_fn=...)`.  Callers
  can substitute a hosted re-ranker (Cohere, Jina) by passing a custom callable.
- Set `rerank_top_n=0` to skip re-ranking entirely and benchmark RRF-only
  quality.
