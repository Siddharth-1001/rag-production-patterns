# Benchmarks

Reproducible benchmarks comparing RAG chunking strategies on Recall@5.

---

## Quick Start

```bash
# Prerequisites: OPENAI_API_KEY set in .env
cd rag-production-patterns
source .venv/bin/activate
python benchmarks/chunking_comparison.py
```

---

## Standard Benchmark: `chunking_comparison.py`

**Dataset:** SQuAD 2.0, validation split, 100 answerable questions  
**Embedding model:** `text-embedding-3-small` (OpenAI)  
**Metric:** Recall@5 — fraction of questions where the gold answer passage  
appears in the top-5 retrieved chunks  
**Random seed:** 42 (fixed for reproducibility — see ADR-005)

### Documenting Your Hardware

Every result you submit must include a hardware header. Edit the top of the
script before your run:

```python
# Hardware used for this run:
#   Machine  : MacBook Pro M2 (16 GB RAM)
#   Python   : 3.11.8
#   CPU only : Yes (no GPU)
#   Date     : 2025-01-15
```

Results without hardware documentation will not be accepted.

### Running the Benchmark

```bash
# Default: FixedChunker and RecursiveChunker (no API cost beyond embeddings)
python benchmarks/chunking_comparison.py

# Expected output:
# | Strategy                          | Recall@5 | Avg chunks/doc | Time (s) |
# |-----------------------------------|----------|----------------|----------|
# | Fixed (512 tok, overlap=64)       | 0.XXX    | XX.X           | XX.X     |
# | Fixed (256 tok, overlap=32)       | 0.XXX    | XX.X           | XX.X     |
# | Recursive (1000 char, overlap=100)| 0.XXX    | XX.X           | XX.X     |
```

### SemanticChunker Benchmark

The SemanticChunker is excluded from the default benchmark because it makes
one embedding API call per sentence (expensive). Run it separately:

```bash
python benchmarks/chunking_comparison.py --semantic
```

---

## Adding a New Strategy to the Benchmark

1. Import your chunker in `chunking_comparison.py`
2. Add it to the `strategies` list:
   ```python
   strategies = [
       ("Fixed (512 tok, overlap=64)", FixedChunker(chunk_size=512, overlap=64)),
       ("My New Strategy", MyChunker(param=value)),  # add here
       ...
   ]
   ```
3. Run against the standard SQuAD baseline (seed=42, 100 questions)
4. Include your hardware spec in the results table
5. Submit the results in your PR

---

## Reproducibility Requirements

All submitted benchmark results must include:

| Field | Example |
|-------|---------|
| Dataset | SQuAD 2.0, validation split, 100 questions |
| Sample seed | 42 |
| Embedding model | `text-embedding-3-small` |
| Hardware | MacBook Pro M2, 16GB RAM, CPU only |
| Python version | 3.11.8 |
| Date | 2025-01-15 |

Results that cannot be reproduced will not be accepted. See ADR-005 for the
benchmark dataset licensing decision.

---

## Benchmark CI Policy

The full benchmark is **not run in default CI** (too expensive, too slow).

```bash
pytest tests/ -v                     # standard CI — benchmarks skipped
pytest tests/ --run-benchmarks -v   # full benchmark run (requires OPENAI_API_KEY)
```
