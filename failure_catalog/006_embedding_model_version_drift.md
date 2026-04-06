# FC-006: Embedding Model Version Drift

**ID:** FC-006
**Severity:** High
**Component:** indexing

## What Breaks

When the embedding model used at query time differs from the model used at index time,
cosine similarity scores become meaningless. The vector space of `text-embedding-3-small`
is not compatible with `text-embedding-ada-002`. Querying a `ada-002`-indexed corpus
with `3-small` embeddings returns near-random results. This failure is invisible in
logs — the system responds with high-confidence retrieval that is actually random.

A subtler version: OpenAI silently releases minor model updates under the same model
name. An index built in January may use a slightly different model than queries in March,
causing gradual quality degradation.

## Root Cause

Embedding models produce vectors in a model-specific latent space. Two different models
(or two versions of the same model) produce incompatible vector spaces. There is no
runtime error — cosine similarity is still computed successfully, but the distances are
semantically meaningless across model versions.

OpenAI's model versioning policy as of 2024: model names like `text-embedding-3-small`
may be updated in-place without a version suffix change.

## Reproduction

```python
# Illustrate the problem with deliberately incompatible fake embedding spaces

def embed_v1(texts):
    """Simulates ada-002 embedding space."""
    import hashlib
    return [[int(c) / 255 for c in hashlib.md5(t.encode()).digest()[:8]] for t in texts]

def embed_v2(texts):
    """Simulates text-embedding-3-small space (different basis)."""
    import hashlib
    return [[int(c) / 255 for c in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

from src.retrieval.vector_store import FAISSVectorStore
from src.base import Chunk

chunks = [
    Chunk("The capital of France is Paris.", "doc", 0, 0, 30),
    Chunk("Python is a programming language.", "doc", 1, 0, 34),
]

# Index with v1
store = FAISSVectorStore()
store.add(chunks, embed_v1([c.text for c in chunks]))

# Query with v2 — silently wrong results
query_embedding = embed_v2(["What is the capital of France?"])[0]
results = store.query(query_embedding, top_k=2)
print("Results:", [c.text for c, _ in results])
# Returns chunks in unpredictable order — the answer chunk is NOT guaranteed first
```

## Detection

- **Store the model name + version as metadata on every indexed chunk.**
  On query, assert that the query embedding model matches the index model.
- **Canary queries:** run 5–10 known-answer queries on every deployment.
  Alert if Recall@3 drops below baseline.
- **Fingerprint your index:** store a hash of `(model_name, model_version, index_date)`
  alongside the vector store. Validate on startup.

## Fix / Mitigation

1. **Pin the model name in your index metadata:**
   ```python
   metadata = {
       "embedding_model": "text-embedding-3-small",
       "index_date": "2025-01-15",
   }
   ```
2. **Re-index on model change.** Any change to the embedding model requires
   a full re-index. Treat model upgrades like schema migrations — plan for downtime
   or use a blue/green index swap.
3. **Use a model version suffix if available** (`text-embedding-3-small-2025-01`).
4. **Never mix models in the same index.**

## Real-World Context

Observed in a product catalog search system. The team upgraded from `ada-002` to
`text-embedding-3-small` to reduce costs. They updated the query-time embedding
call but forgot to re-index the 2.3M product descriptions. For 3 weeks, the search
system returned near-random results for product queries. Because precision looked
reasonable on popular head queries (which have many near-duplicates), the failure
wasn't caught until a user reported that searching "blue running shoes size 10"
returned "red formal trousers".
