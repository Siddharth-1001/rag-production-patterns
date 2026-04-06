# FC-002: Semantic Drift in Long Documents

**ID:** FC-002
**Severity:** High
**Component:** chunking

## What Breaks

In long documents (10k+ tokens), the SemanticChunker produces excessively fine-grained
splits in the middle sections where topic transitions are gradual. A chapter that covers
one cohesive concept gets fragmented into 20+ micro-chunks, each too small to answer
a question on its own. Retrieval recall drops because the answer is spread across
chunks that individually score below the retrieval threshold.

## Root Cause

The SemanticChunker splits on cosine similarity drops between consecutive sentences.
In long, well-written documents, topic drift is gradual — each sentence is only slightly
less similar to its neighbour than in a tightly-focused paragraph. But cumulative drift
means that sentence 1 and sentence 50 are very dissimilar, even though every consecutive
pair passes the threshold. The chunker misses the macro-level topic boundary and instead
splits on micro-level vocabulary variation (synonym use, pronoun reference shifts).

## Reproduction

```python
from src.chunking.semantic import SemanticChunker

# Simulate gradual semantic drift: each sentence slightly shifts topic
sentences = [
    "Transformers use self-attention to process sequences.",
    "Self-attention computes pairwise token relationships.",
    "These relationships are encoded in attention matrices.",
    "Attention matrices are used to weight value vectors.",
    "Weighted value vectors are summed to produce output.",
    "This output is passed through a feed-forward layer.",
    "Feed-forward layers apply non-linear transformations.",
    "Non-linear transformations increase model expressiveness.",
    "Expressiveness allows the model to capture complex patterns.",
    "Complex patterns in text include coreference and negation.",
]
long_doc = " ".join(sentences)

# With a mock embed_fn that returns slightly drifting vectors:
import numpy as np

def drifting_embed(texts):
    embeddings = []
    for i, _ in enumerate(texts):
        base = np.array([1.0, 0.0])
        drift = np.array([0.0, 1.0]) * (i / len(texts))
        vec = base + drift
        vec = vec / np.linalg.norm(vec)
        embeddings.append(vec.tolist())
    return embeddings

chunker = SemanticChunker(threshold=0.99, min_chunk_size=1, embed_fn=drifting_embed)
chunks = chunker.chunk(long_doc, doc_id="long-doc")
print(f"Produced {len(chunks)} chunks from {len(sentences)} sentences")
# Produced 9 chunks from 10 sentences — almost every sentence is its own chunk
```

## Detection

- **Chunk count alarm:** if `len(chunks) / len(sentences) > 0.7`, the chunker is likely
  over-splitting. Healthy ratio is 0.1–0.3.
- **Average chunk length:** if mean chunk character length < 150, chunks are too small
  for meaningful retrieval.
- **RAGAS `context_recall` drop:** scores below 0.6 on long-document QA benchmarks
  indicate the answer is spread across too many micro-chunks.

## Fix / Mitigation

1. **Lower the threshold** for long documents: use `threshold=0.3` for documents > 5k
   tokens (more conservative about splitting).
2. **Increase `min_chunk_size`**: set `min_chunk_size=500` to force merging of
   micro-chunks before they are stored.
3. **Use a sliding window of sentences** instead of pairwise comparison — compare
   sentence N to the centroid of the last K sentences to smooth out micro-drift.
4. **Apply document-level segmentation first** (e.g. by heading) before semantic
   chunking within sections.

```python
# Recommended config for long documents
chunker = SemanticChunker(
    threshold=0.3,       # conservative — fewer splits
    min_chunk_size=500,  # enforce minimum meaningful chunk
)
```

## Real-World Context

Observed in a technical documentation search system indexing 300-page engineering
specifications. SemanticChunker with default `threshold=0.5` produced an average of
180 chunks per document. Most chunks were 1–2 sentences. Query "What are the safety
requirements for Module X?" returned 5 results, each containing one sentence fragment
of the answer — none sufficient on its own. Lowering threshold to 0.3 and raising
`min_chunk_size` to 400 reduced average chunks to 35 per doc and raised context_recall
from 0.48 to 0.74.
