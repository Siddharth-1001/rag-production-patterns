# ADR-003: RAGAS Version Pinning and LLM Judge Model

**Date:** 2025
**Status:** Accepted

## Context

The RAGAS library (`ragas`) introduced significant API breaking changes in version 0.1.
The metric interfaces, `Dataset` format requirements, and LLM judge invocation all
changed. If we do not pin a specific version, CI will break when RAGAS publishes a
new release. We also need to decide which LLM model RAGAS uses as its judge —
this directly affects metric score comparability across benchmark runs.

## Decision

**Pin:** `ragas>=0.1.0,<0.2.0` in `requirements.txt`.
**Judge model:** `gpt-4o-mini` (default), overridable via `RAGASHarness(llm_model=...)`.

## Alternatives Considered

| RAGAS Version | Notes |
|---------------|-------|
| `ragas<0.1` (legacy) | Deprecated API; no active maintenance; incompatible Dataset format |
| `ragas>=0.1,<0.2` ✅ | Stable API; actively maintained; supports latest metrics |
| `ragas>=0.1` (unpinned) | Risk of breaking changes on 0.2 release |

| Judge Model | Quality | Cost per 1k eval | Notes |
|-------------|---------|-----------------|-------|
| `gpt-3.5-turbo` | Lower calibration on domain-specific content | ~$0.01 | Fast; good for development |
| `gpt-4o-mini` ✅ | Good calibration; cost-efficient | ~$0.05 | Best default balance |
| `gpt-4o` | Highest calibration | ~$0.50 | Use for final benchmark validation |
| Open-source (llama3) | Variable; requires hosting | Free | Not reproducible across setups |

## Rationale

- **`ragas>=0.1,<0.2`:** The 0.1.x series has a stable API. Pinning to `<0.2` ensures
  we catch breaking changes explicitly and update the harness deliberately rather than
  silently.
- **`gpt-4o-mini` as judge:** Substantially better calibration than GPT-3.5 on
  domain-specific content (see FC-007) at 5× lower cost than GPT-4o. All published
  benchmark results in this repo use `gpt-4o-mini`.
- **Overridable judge:** The `RAGASHarness(llm_model=...)` parameter allows callers
  to use `gpt-4o` for final validation or `gpt-3.5-turbo` for cheap development runs.

## Consequences

- `requirements.txt` pins `ragas>=0.1.0,<0.2.0`. When RAGAS 0.2 is released, a
  maintainer must review the breaking changes, update the harness, and supersede this ADR.
- All benchmark results published in this repo must state the judge model used.
  A `gpt-3.5-turbo` evaluation is NOT directly comparable to a `gpt-4o-mini` evaluation.
- API cost estimate for a full 100-question benchmark evaluation: ~$0.50 with `gpt-4o-mini`.
