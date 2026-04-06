# FC-003: BM25 Vocabulary Mismatch (OOV Queries)

**ID:** FC-003
**Severity:** High
**Component:** retrieval

## What Breaks

BM25 is a bag-of-words model. When a user's query uses vocabulary that does not
appear verbatim in the indexed corpus — synonyms, abbreviations, domain jargon,
or foreign terms — BM25 returns zero-score results for every document. In a hybrid
pipeline, this silently degrades to dense-only retrieval with no warning. In a
BM25-only pipeline, it returns nothing.

A special case: if the BM25 index is queried before any documents are indexed
(cold-start), `rank_bm25.BM25Okapi` raises a `ZeroDivisionError` with no
diagnostic message.

## Root Cause

BM25 computes `IDF × TF` using exact token matches after lowercasing and
punctuation stripping. Semantic similarity, stemming, and lemmatisation are
not applied. A query for "ML model inference latency" scores zero against a
document that only contains "machine learning prediction speed" — every token
is an out-of-vocabulary miss.

Cold-start root cause: `BM25Okapi` computes `avgdl = total_tokens / N` in
`__init__`. With `N=0`, this is `ZeroDivisionError`.

## Reproduction

```python
from src.retrieval.bm25 import BM25Index
from src.base import Chunk

chunks = [
    Chunk("Machine learning model prediction speed benchmark", "doc", 0, 0, 50),
    Chunk("Neural network inference throughput measurement", "doc", 1, 0, 48),
]

index = BM25Index()
index.build(chunks)

# OOV query — no token overlap with corpus
results = index.query("ML model inference latency")
print(f"BM25 results: {len(results)}")  # → 0 (all zero scores filtered)

# Cold-start: querying before build()
cold_index = BM25Index()
try:
    cold_index.query("anything")
except RuntimeError as e:
    print(f"Cold-start error: {e}")
# → RuntimeError: BM25Index has not been built. Call .build(chunks) first.
```

## Detection

- **Zero sparse hits:** log `len(bm25_results)` per query. If > 20% of queries
  return 0 BM25 results, vocabulary mismatch is likely.
- **Cold-start:** assert `index.is_built` in your service health check before
  routing the first request.
- **Sparse/dense divergence:** if BM25 and dense retrievers consistently return
  non-overlapping result sets (RRF overlap < 10%), the vocabularies are misaligned.

## Fix / Mitigation

1. **Rely on hybrid retrieval:** the dense vector component handles semantic
   similarity. BM25 zero-hits degrade gracefully to dense-only in `HybridRetriever`.
2. **Query expansion:** before BM25 query, expand the query with synonyms using
   a lightweight word2vec model or a predefined domain glossary.
3. **Add stemming/lemmatisation** to `_tokenize()` using `nltk.stem.PorterStemmer`:
   ```python
   from nltk.stem import PorterStemmer
   _stemmer = PorterStemmer()

   def _tokenize(text: str) -> list[str]:
       tokens = text.lower().translate(...).split()
       return [_stemmer.stem(t) for t in tokens]
   ```
4. **Warm-up documents:** ingest a seed corpus before the service accepts traffic
   so the index is never empty. Add a liveness probe that calls `index.is_built`.

## Real-World Context

Observed in a customer support knowledge base with 8k articles. Support agents used
internal shorthand ("MTTR", "P0 incident", "OOM kill") that never appeared in article
text (articles used "mean time to recovery", "critical outage", "out-of-memory error").
BM25 returned empty for ~35% of agent queries. Adding a domain glossary for query
expansion and relying on dense retrieval for the remaining cases reduced zero-result
queries to < 3%.
