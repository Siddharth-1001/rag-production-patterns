# FC-005: Context Window Overflow Silently Truncates Chunks

**ID:** FC-005
**Severity:** Critical
**Component:** pipeline

## What Breaks

When retrieved chunks are concatenated into the LLM prompt, the total token count
can exceed the model's context window. Most LLM APIs silently truncate the input
rather than raising an error. The LLM answers from an incomplete context — typically
the last retrieved chunks are dropped — and the response looks correct but is missing
critical information. There is no error, warning, or indication that truncation occurred.

## Root Cause

The pipeline concatenates `top_k` chunks into a prompt template without measuring
total token count. At `top_k=10` with `chunk_size=512`, the context alone is 5,120
tokens before the system prompt, query, or generation budget is added. With GPT-3.5
(4k context) or even GPT-4 (8k context), this silently overflows.

The OpenAI API does not raise an exception — it truncates the `messages` array from
the end of the last message. Since chunks are typically appended in order of relevance
(most relevant first), the least relevant chunks are dropped first. But with high-recall
retrieval, the "least relevant" chunk might still be necessary to answer the question.

## Reproduction

```python
from src.chunking.fixed import FixedChunker
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

# Generate chunks that will overflow a 4k context
chunker = FixedChunker(chunk_size=512, overlap=64)
chunks = chunker.chunk("word " * 5000, doc_id="big-doc")

# Simulate what the pipeline does: concatenate top_k chunks
top_k = 10
context = "\n\n".join(c.text for c in chunks[:top_k])
system_prompt = "You are a helpful assistant. Answer based on the context."
query = "What is the main topic?"

total_tokens = len(enc.encode(system_prompt + context + query))
print(f"Total tokens: {total_tokens}")  # → ~5,200
print(f"Exceeds GPT-3.5 4k limit: {total_tokens > 4096}")  # → True
# Silent truncation: no error raised, last chunks silently dropped
```

## Detection

- **Always count tokens before sending to the LLM.** Log a WARNING when
  `total_tokens > model_context_limit * 0.9`.
- **Track `context_recall` in RAGAS evaluation.** A sudden drop in context_recall
  without a change in chunking strategy indicates truncation.
- **Monitor prompt construction:** log `len(chunks_used)` vs `top_k`. If they
  diverge, truncation is happening at the prompt layer.

## Fix / Mitigation

1. **Budget tokens explicitly** in the pipeline before prompt construction:
   ```python
   def build_context(chunks, max_tokens=2000):
       enc = tiktoken.get_encoding("cl100k_base")
       context_parts = []
       used_tokens = 0
       for chunk in chunks:
           chunk_tokens = len(enc.encode(chunk.text))
           if used_tokens + chunk_tokens > max_tokens:
               break
           context_parts.append(chunk.text)
           used_tokens += chunk_tokens
       return "\n\n".join(context_parts)
   ```
2. **Use smaller chunks.** `chunk_size=256` with `top_k=5` is safer than
   `chunk_size=512` with `top_k=10`.
3. **Use a model with a larger context window** (GPT-4o: 128k, Claude 3: 200k)
   when document coverage is critical.
4. **Warn explicitly** when chunks are dropped rather than truncating silently.

## Real-World Context

Observed in a legal research assistant using GPT-3.5-turbo (4k context). The
pipeline retrieved 8 chunks of 512 tokens each — 4,096 tokens of context alone,
leaving zero budget for the query or generation. The API silently dropped the
last 3 chunks. The system appeared to work (no errors) but consistently missed
dates and clause numbers that were in the dropped chunks. Discovered only when
RAGAS context_recall dropped to 0.31 on a manual audit.
