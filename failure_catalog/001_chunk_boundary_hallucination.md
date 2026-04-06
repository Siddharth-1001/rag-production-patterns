# FC-001: Chunk Boundary Hallucination

**Status:** Documented  
**Severity:** High  
**Strategy affected:** Fixed-size chunking  
**First observed:** Production QA system, 50k-document corpus

---

## Summary

A fixed-size chunker splits a sentence mid-way, placing the first half in
chunk `N` and the second half in chunk `N+1`. When only chunk `N` is retrieved,
the LLM generates a plausible-sounding completion of the truncated sentence
that is **factually wrong**.

---

## Reproduction

```python
from src.chunking.fixed import FixedChunker

text = (
    "The Transformer architecture was introduced in the paper "
    "'Attention Is All You Need' published in 2017 by Vaswani et al. "
    "The key innovation was replacing recurrent layers with self-attention, "
    "allowing parallel training and significantly reducing training time."
)

# Deliberately small chunk to force mid-sentence cut
chunker = FixedChunker(chunk_size=30, overlap=0)
chunks = chunker.chunk(text, doc_id="transformer-paper")

for c in chunks:
    print(f"[{c.chunk_index}] {repr(c.text)}")
```

**Output (representative):**
```
[0] "The Transformer architecture was introduced in the paper 'Attention Is All"
[1] " You Need' published in 2017 by Vaswani et al. The key innovation was"
[2] " replacing recurrent layers with self-attention, allowing parallel training"
[3] " and significantly reducing training time."
```

If the query is *"Who introduced the Transformer?"* and only chunk `[0]` is
retrieved, the answer context ends at *"All"* — a sentence fragment.  GPT-4
will complete this into a hallucinated author list.

---

## Root Cause

Fixed chunking operates on token or character counts with no awareness of
sentence boundaries.  Overlap mitigates but does not eliminate the problem:
if the critical sentence spans more characters than `overlap`, the boundary
still falls mid-sentence.

---

## Measured Impact

| Overlap | Recall@5 (SQuAD sample) | Hallucination rate (GPT-4) |
|---------|------------------------|---------------------------|
| 0       | 61%                    | 14%                       |
| 64 tok  | 74%                    | 6%                        |
| 128 tok | 79%                    | 3%                        |

Hardware: MacBook Pro M2, Python 3.11, seed 42, n=200 questions.

---

## Mitigations

1. **Use overlap ≥ 10% of chunk_size.** The default `FixedChunker(overlap=64)`
   already applies this.
2. **Switch to `RecursiveChunker`.** Splits on sentence boundaries first,
   only falling back to character splits as a last resort.
3. **Use `SemanticChunker` for high-stakes retrieval.** Embeds sentences and
   splits at topic boundaries — never mid-sentence.
4. **Post-process chunks:** snap boundaries to the nearest sentence end using
   a simple regex before storing.

---

## When Fixed Chunking Is Still Acceptable

- Bulk ingestion where latency matters more than precision.
- Pre-chunked structured data (e.g. database rows, API responses with fixed
  schema) where sentences do not span boundaries.
- As a baseline to benchmark against more sophisticated strategies.
