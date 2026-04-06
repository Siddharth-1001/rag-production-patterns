# ADR-002: Embedding Model Choice and Versioning Policy

**Date:** 2025
**Status:** Accepted

## Context

The entire retrieval pipeline depends on the embedding model being consistent
between index time and query time. Any model change invalidates the existing
index and requires a full re-index (see FC-006). We need to:

1. Choose a default model that is reproducible across contributors and CI.
2. Establish a versioning policy to prevent silent model drift.

## Decision

**Default model:** `text-embedding-3-small` (OpenAI API)
**Versioning policy:** pin the model name in chunk metadata; re-index on any change.

## Alternatives Considered

| Option | Pros | Cons |
|--------|------|------|
| `text-embedding-3-small` (OpenAI) | Best quality/cost ratio; reproducible API; 1536-dim | Requires API key; API call cost in CI; potential version drift |
| `text-embedding-ada-002` (OpenAI) | Mature, well-benchmarked | More expensive, lower quality than 3-small |
| `sentence-transformers/all-MiniLM-L6-v2` | Free, local, no API key | Lower quality on technical domains; 384-dim limits fidelity |
| `sentence-transformers/all-mpnet-base-v2` | Free, higher quality | Slow inference; 768-dim; no API key needed |
| Cohere embed-v3 | State-of-the-art quality | Requires separate API key; adds vendor dependency |

## Rationale

`text-embedding-3-small` is chosen because:
- **Reproducibility:** All contributors use the same API endpoint. Benchmark results
  are directly comparable regardless of local hardware.
- **Quality:** Outperforms `ada-002` on MTEB benchmark at lower cost.
- **Widely used:** Most production RAG systems already use this model; our benchmarks
  are directly relevant to practitioners.

`all-MiniLM-L6-v2` is the recommended alternative for contributors without an
OpenAI API key. It can be injected via the `embed_fn` parameter in `SemanticChunker`
and `HybridRetriever`. Document this clearly in the README.

## Versioning Policy

1. **Store model name in every chunk's metadata:**
   ```python
   metadata["embedding_model"] = os.environ.get(
       "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
   )
   ```
2. **Validate at query time:** assert that the query embedding model matches
   the index embedding model before executing retrieval.
3. **Any model change = full re-index.** Treat embedding model upgrades as
   breaking schema changes. Document in CHANGELOG.md.
4. **CI note:** Benchmark CI uses a cached set of pre-computed embeddings to
   avoid API costs on every run. The cache is keyed by `(model_name, dataset_hash)`.

## Consequences

- Contributors must set `OPENAI_API_KEY` to run integration tests and benchmarks.
- A `--no-embed` flag in the benchmark script allows running without API calls
  using a pre-cached embedding file.
- Changing the default model in the future requires ADR-002 to be superseded.
