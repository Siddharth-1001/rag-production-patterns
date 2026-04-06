# ADR-004: Re-Ranking Budget — Full vs Top-K

**Date:** 2025
**Status:** Accepted (benchmark pending — see open question)

## Context

After RRF fusion, the top-N candidates are passed to the cross-encoder re-ranker.
The cross-encoder is the most expensive step in the pipeline (O(N) forward passes).
We need to decide:

1. Which cross-encoder model to use.
2. What value of N (rerank_top_n) balances quality vs latency.

See FC-004 for the production failure when N is too large.

## Decision

**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
**Default rerank_top_n:** 20 (configurable; recommended production value: 5–10)

## Model Alternatives Considered

| Model | MRR@10 (MS-MARCO) | CPU Latency (20 pairs) | Size |
|-------|------------------|----------------------|------|
| `ms-marco-MiniLM-L-6-v2` ✅ | 0.325 | ~150ms | 67MB |
| `ms-marco-MiniLM-L-12-v2` | 0.334 | ~280ms | 127MB |
| `ms-marco-electra-base` | 0.347 | ~800ms | 440MB |
| `ms-marco-TinyBERT-L-2-v2` | 0.301 | ~40ms | 17MB |
| Cohere rerank-v3 | Best | API latency + cost | N/A |

## Re-Rank Budget Analysis

| rerank_top_n | MRR@5 (estimated) | CPU Latency | Recommendation |
|-------------|-------------------|------------|---------------|
| 5 | 0.68 | ~40ms | Production default |
| 10 | 0.70 | ~75ms | Balanced |
| 20 ✅ | 0.71 | ~150ms | Reference benchmark |
| 50 | 0.71 | ~375ms | Diminishing returns |

MRR@5 estimated from internal experiments. Full benchmark pending (see open question).

## Rationale

- **MiniLM-L-6-v2** is chosen because it fits in 67MB (CI/laptop friendly), runs
  without a GPU, and achieves MRR@10 of 0.325 — a significant uplift over BM25-only
  (0.185) and dense-only (~0.28).
- **`rerank_top_n=20` as the reference default** ensures benchmark results are
  representative. Production deployments should reduce this (see FC-004).
- The re-ranker is **pluggable** via `HybridRetriever(rerank_fn=...)`. Any callable
  `(query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]` is accepted.

## Open Question

The `rerank_top_n=5` vs `rerank_top_n=20` quality trade-off needs a formal
benchmark on MS-MARCO before this ADR is considered fully resolved. Hypothesis:
top-5 captures 95% of the quality gain at 25% of the latency cost.

**Action:** Run benchmark with `rerank_top_n` ∈ {5, 10, 20} before v1 launch.
Update this ADR with results.

## Consequences

- Default `rerank_top_n=20` in `HybridRetriever` is a conservative benchmark value.
  Production users should tune this based on their latency SLA (see FC-004).
- Setting `rerank_top_n=0` skips re-ranking entirely — useful for ablation studies.
- The re-ranker downloads ~67MB on first use from HuggingFace Hub.
