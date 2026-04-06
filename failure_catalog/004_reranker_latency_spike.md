# FC-004: Re-Ranker Latency Spike at Scale

**ID:** FC-004
**Severity:** Medium
**Component:** retrieval

## What Breaks

The cross-encoder re-ranker runs inference on every `(query, chunk)` pair
sequentially on CPU. With `rerank_top_n=20` and average chunk length of 300
tokens, a single query takes 150–200ms on a modern laptop. Under concurrent
load (10+ simultaneous users), re-ranker latency compounds and p99 latency
exceeds 5 seconds — unacceptable for interactive applications.

## Root Cause

Cross-encoders require a full forward pass through a transformer for each pair.
Unlike bi-encoders (which pre-compute chunk embeddings offline), cross-encoders
cannot cache intermediate results. The `sentence-transformers` `CrossEncoder.predict()`
method processes pairs in batches, but on CPU with long sequences, batch inference
is still O(N × sequence_length²) per request.

The failure is silent: latency degrades smoothly under load and looks like an
infrastructure problem rather than a model scaling problem.

## Reproduction

```python
import time
from src.base import Chunk
from src.retrieval.reranker import _default_rerank_fn

# Simulate 20 candidate chunks of realistic length
chunks = [
    Chunk(
        text="A" * 300,  # 300-char chunk approximating real content
        doc_id="doc",
        chunk_index=i,
        start_char=0,
        end_char=300,
    )
    for i in range(20)
]

query = "What is the performance benchmark for this system?"

start = time.perf_counter()
results = _default_rerank_fn(query, chunks)
elapsed = time.perf_counter() - start

print(f"Re-rank 20 chunks: {elapsed:.3f}s")
# CPU: ~0.15–0.25s per call
# Under 10 concurrent requests: p99 > 2s
```

## Detection

- **P99 latency alert:** instrument `HybridRetriever.retrieve()` with timing.
  Alert if p99 > 500ms under normal load.
- **Re-ranker proportion:** log time spent in re-ranker vs total retrieval time.
  If re-ranker > 70% of total retrieval time, it is the bottleneck.
- **Latency vs `rerank_top_n` correlation:** if latency scales linearly with
  `rerank_top_n`, the re-ranker is the bottleneck (not BM25 or FAISS).

## Fix / Mitigation

1. **Reduce `rerank_top_n`:** set `rerank_top_n=5` instead of 20. Benchmarks
   show only ~8% quality loss (MRR@5) vs full re-rank. See ADR-004.
2. **Use GPU inference:** pass `device="cuda"` to `CrossEncoder`. Reduces
   20-pair latency from ~180ms to ~15ms.
3. **Async/batched re-ranking:** collect queries over a 50ms window and batch
   them into a single `CrossEncoder.predict()` call.
4. **Skip re-ranking for high-confidence RRF results:** if the top RRF score
   is > 2× the second score, the ranking is unambiguous — skip the re-ranker.
5. **Use a faster re-ranker:** `cross-encoder/ms-marco-TinyBERT-L-2-v2` is 4×
   faster with ~5% MRR loss vs MiniLM-L-6.

```python
# Quick fix: reduce rerank_top_n
retriever = HybridRetriever(
    ...,
    rerank_top_n=5,  # was 20
)
```

## Real-World Context

Observed in an internal enterprise search tool serving 50 concurrent engineers.
Default `rerank_top_n=20` caused p99 latency of 3.2s under peak load. Reducing
to `rerank_top_n=5` brought p99 to 380ms with no user-reported quality regression.
Offline evaluation confirmed MRR@5 dropped from 0.71 to 0.68 — within acceptable
tolerance for the use case.
