# FC-001: Chunk Boundary Hallucination

**ID:** FC-001
**Severity:** Critical
**Component:** chunking

## What Breaks

A fixed-size chunker severs a sentence mid-way, placing the first half in chunk N
and the second half in chunk N+1. When only chunk N is retrieved, the LLM generates
a plausible-sounding completion of the truncated sentence that is factually wrong.

## Root Cause

Fixed chunking operates on token or character counts with zero awareness of sentence
boundaries. The overlap parameter reduces but does not eliminate the problem: if the
critical sentence spans more characters than `overlap`, the boundary still falls
mid-sentence. The LLM then hallucinates the missing half from its parametric memory.

## Reproduction

```python
from src.chunking.fixed import FixedChunker

text = (
    "The Transformer architecture was introduced in 'Attention Is All You Need' "
    "published in 2017 by Vaswani et al. The key innovation was replacing recurrent "
    "layers with self-attention, allowing parallel training and reducing training time."
)

# Small chunk to force a mid-sentence cut
chunker = FixedChunker(chunk_size=30, overlap=0)
chunks = chunker.chunk(text, doc_id="transformer-paper")

for c in chunks:
    print(f"[{c.chunk_index}] {repr(c.text)}")
# [0] "The Transformer architecture was introduced in 'Attention Is All"
# [1] " You Need' published in 2017 by Vaswani et al. ..."
# Query: "Who introduced the Transformer?" → context ends mid-sentence → hallucination
```

## Detection

- Monitor answer faithfulness via RAGAS `faithfulness` score — drops below 0.7 signal
  this pattern at scale.
- Log retrieval context length: if `sum(len(c.text) for c in chunks) < query_budget * 0.5`,
  chunks may be truncated.
- A/B test: identical queries answered with fixed vs recursive chunking; divergent answers
  on factual questions indicate boundary artifacts.

## Fix / Mitigation

1. **Increase overlap to ≥ 10% of chunk_size.** `FixedChunker(chunk_size=512, overlap=64)` is the minimum; `overlap=128` is safer for dense prose.
2. **Switch to `RecursiveChunker`** — splits on sentence boundaries first, only falling back to character-level as a last resort.
3. **Use `SemanticChunker`** for high-stakes retrieval — never splits mid-sentence.
4. **Post-process chunk boundaries:** snap to nearest sentence end using a regex before storage.

```python
import re

def snap_to_sentence_end(text: str) -> str:
    """Trim text to the last complete sentence."""
    match = re.search(r'[.!?][^.!?]*$', text)
    if match:
        return text[:match.start() + 1]
    return text
```

## Real-World Context

Observed in a B2B SaaS document search system indexing legal contracts (~50k documents).
Fixed chunker (512 tokens, no overlap) was splitting clause numbers from their definitions.
Queries about specific liability clauses returned hallucinated dollar amounts — the chunker
had split "shall not exceed $5,000,000" across a boundary. Faithfulness score was 0.54.
Switching to `RecursiveChunker` with overlap=100 raised faithfulness to 0.81.
