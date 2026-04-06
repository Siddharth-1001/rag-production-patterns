# FC-002: BM25 Cold-Start Crash

**Status:** Documented  
**Severity:** Medium  
**Component affected:** `src/retrieval/bm25.py` — `BM25Index`  
**First observed:** Staging environment, first request after deployment

---

## Summary

When a new deployment starts and the BM25 index has not yet been populated
(corpus is empty), the first incoming query crashes with a confusing error
from `rank_bm25` instead of a clear diagnostic message.  In the worst case,
an unhandled exception propagates to the user.

---

## Reproduction

```python
from src.retrieval.bm25 import BM25Index

index = BM25Index()

# Never call index.build(...) — simulating cold start

try:
    results = index.query("transformer attention")
except RuntimeError as e:
    print(f"Caught expected error: {e}")
```

**Output:**
```
Caught expected error: BM25Index has not been built. Call .build(chunks) first.
```

The `BM25Index` in this repo **already guards against this** (see
`src/retrieval/bm25.py:is_built`).  The failure mode is documented here
because:

1. It still occurs in integrations that use `rank_bm25` directly without the
   wrapper.
2. It is a common pattern in systems that initialize indexes lazily.

---

## Original Error (bare rank_bm25)

```python
from rank_bm25 import BM25Okapi

# Attempting to query empty corpus
bm25 = BM25Okapi([])  
scores = bm25.get_scores(["transformer"])
# → ZeroDivisionError: float division by zero
```

The root `ZeroDivisionError` gives no indication that the corpus is empty.

---

## Root Cause

`rank_bm25.BM25Okapi` computes average document length in `__init__`.  With an
empty corpus, this results in `avgdl = 0`, causing a `ZeroDivisionError` on
the first call to `get_scores`.  No corpus-empty guard exists in the library.

---

## Mitigations

1. **Always use `BM25Index.build()` before `BM25Index.query()`.**  The wrapper
   raises a `RuntimeError` with a clear message instead.
2. **Health check at startup:** assert `index.is_built` before the service
   begins serving requests.
3. **Warm-up documents:** ingest a small seed corpus during deployment
   initialization so the index is never empty in production.
4. **Graceful degradation:** if BM25 is unavailable, fall back to vector-only
   retrieval.  The `HybridRetriever` can be configured with `rerank_top_n=0`
   and bypassing sparse results.

---

## Detection

Add a liveness probe that calls `index.is_built` after startup and before
the first request is routed to the retriever.  Alert if false after the warm-up
period.
