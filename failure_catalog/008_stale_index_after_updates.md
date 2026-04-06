# FC-008: Stale Index After Document Updates

**ID:** FC-008
**Severity:** High
**Component:** indexing

## What Breaks

When source documents are updated, deleted, or superseded, the vector store and BM25
index continue to serve chunks from the old version. A query returns outdated information
with no indication that newer content exists. In the worst case, a document is deleted
(e.g. a recalled product specification, a superseded policy), but its chunks remain
retrievable indefinitely.

## Root Cause

Vector stores like ChromaDB and FAISS do not have a built-in TTL or change-detection
mechanism. The `RAGPipeline.ingest()` method adds new chunks but does not remove old
ones unless `reset()` is called first. BM25 is rebuilt from scratch each time, but if
`ingest()` is called incrementally (adding only new documents), old document chunks
persist in the vector store.

The failure is invisible: FAISS has no concept of document versions, and cosine
similarity doesn't distinguish between a current and a superseded chunk.

## Reproduction

```python
from src.retrieval.vector_store import FAISSVectorStore
from src.base import Chunk

store = FAISSVectorStore()

# Version 1 of a policy document
v1_chunk = Chunk(
    text="The refund policy allows 30 days for returns.",
    doc_id="policy-v1",
    chunk_index=0,
    start_char=0,
    end_char=44,
)
store.add([v1_chunk], [[1.0, 0.0, 0.0]])

# Policy updated: now 14 days
v2_chunk = Chunk(
    text="The refund policy allows 14 days for returns.",
    doc_id="policy-v2",
    chunk_index=0,
    start_char=0,
    end_char=44,
)
store.add([v2_chunk], [[0.99, 0.1, 0.0]])  # very similar embedding

# Query: both versions are returned — old policy is still live
results = store.query([1.0, 0.0, 0.0], top_k=2)
for chunk, score in results:
    print(f"[{score:.3f}] {chunk.doc_id}: {chunk.text}")
# [0.500] policy-v1: The refund policy allows 30 days for returns.  ← STALE
# [0.476] policy-v2: The refund policy allows 14 days for returns.
```

## Detection

- **Track document versions in chunk metadata:**
  ```python
  metadata = {"doc_id": "policy", "version": "2025-03-15", "is_current": True}
  ```
  Filter retrieved chunks to `is_current=True` at query time.
- **Monitor index freshness:** log the oldest `index_date` metadata value in
  the vector store. Alert if any document's index age > your update SLA.
- **Canary queries on known-updated content:** after each re-index, run a query
  that should return the new content. Fail the deployment if it returns the old version.

## Fix / Mitigation

1. **Delete before re-indexing.** Use ChromaDB's `collection.delete(ids=[...])` to
   remove old chunk IDs before adding new versions.
   ```python
   # Delete old version chunks
   old_ids = [f"policy-v1:{i}" for i in range(old_chunk_count)]
   collection.delete(ids=old_ids)
   # Then add new version
   store.add(new_chunks, new_embeddings)
   ```
2. **Namespace by version:** store chunks with a version prefix in `doc_id`
   (`"policy-v2:0"`) and filter at query time using metadata.
3. **Full re-index on schedule:** for corpora that update infrequently,
   call `store.reset()` and re-index everything nightly.
4. **Implement a document registry:** maintain a separate store of `{doc_id: latest_version}`
   and filter retrieved chunks to the latest version.

## Real-World Context

Observed in a compliance document search system for a financial services firm.
Regulatory guidelines were updated quarterly but the vector index was never purged.
After 12 months, 23% of retrievable chunks referenced superseded regulations.
A compliance officer queried capital requirement rules and received a mix of 2023
and 2024 guidelines — the 2023 thresholds were lower. A full re-index on a monthly
schedule resolved the issue.
