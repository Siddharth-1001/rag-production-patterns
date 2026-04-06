# ADR-005: Benchmark Dataset Licensing and Distribution

**Date:** 2025
**Status:** Accepted

## Context

The chunking benchmark uses SQuAD 2.0 and/or MS-MARCO for reproducible Recall@5
evaluation. We need to decide:

1. Which dataset(s) to use as the standard benchmark.
2. Whether to distribute the dataset directly or fetch it at benchmark runtime.
3. How to handle licensing for an open-source project.

## Decision

**Primary dataset:** SQuAD 2.0 (100-question sample, seed=42), fetched at runtime
via HuggingFace `datasets` library.
**Distribution policy:** Do NOT bundle dataset files in the repository. Always
fetch via `load_dataset()` at benchmark runtime.

## Alternatives Considered

| Dataset | License | Size | Quality | Distribution |
|---------|---------|------|---------|-------------|
| SQuAD 2.0 ✅ | CC BY-SA 4.0 | 130k QA pairs | High quality, well-known | HuggingFace Hub |
| MS-MARCO | Microsoft Research License | 1M passages | Production-scale | HuggingFace Hub |
| Natural Questions | CC BY-SA 3.0 | 300k examples | Realistic web queries | HuggingFace Hub |
| TriviaQA | Apache 2.0 | 95k QA pairs | Diverse | HuggingFace Hub |
| Bundle in repo | N/A | Any | Any | Direct (fast CI) |

## Rationale

- **SQuAD 2.0** is used because: it is the most widely benchmarked QA dataset
  (results are comparable to published research), it is CC BY-SA 4.0 compatible
  with our MIT license for attribution purposes, and it is small enough (130k examples)
  that a 100-sample subset runs in minutes.
- **Fetch at runtime, never bundle:** bundling dataset files raises copyright and
  distribution questions even for permissively-licensed data. Using `load_dataset()`
  delegates distribution to HuggingFace, which has its own terms with dataset owners.
- **MS-MARCO** is available as an alternative for production-scale benchmarks but
  its Microsoft Research License has commercial use restrictions. Use only for
  non-commercial research validation.

## Reproducibility Controls

Every benchmark run must document:
```
Dataset: SQuAD 2.0 (squad_v2), validation split
Sample size: 100 questions (answerable only)
Random seed: 42
Embedding model: text-embedding-3-small (see ADR-002)
Hardware: [document in benchmark script header]
Python version: [document in benchmark script header]
```

## CI Policy

The full benchmark (`benchmarks/chunking_comparison.py`) is NOT run in default CI
due to API cost and runtime. It is gated behind a manual trigger or the
`--run-benchmarks` pytest flag:

```bash
pytest tests/ -v                          # standard CI — no benchmark
pytest tests/ -v --run-benchmarks        # full benchmark (requires OPENAI_API_KEY)
```

## Consequences

- Contributors must have internet access to run benchmarks (HuggingFace dataset download).
- Benchmark results published in this repo are only comparable when using the same
  dataset, sample, seed, and embedding model. Always include these in result tables.
- Adding a new benchmark dataset requires a new ADR to document the licensing decision.
