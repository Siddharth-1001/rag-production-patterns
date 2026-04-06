# Project Charter

## Mission

Build a production-grade, open-source RAG reference implementation that documents
real failure modes, provides reproducible benchmarks, and serves as a learning
resource for engineers building retrieval-augmented generation systems.

## Goals

1. **Document what breaks** — Every production failure mode gets a catalog entry
   with root cause, reproduction steps, detection strategies, and fixes.
2. **Provide reproducible benchmarks** — All results must be reproducible with
   a fixed seed, documented hardware, and pinned dependencies.
3. **Stay framework-agnostic** — No LangChain, LlamaIndex, or other framework
   dependency. All components are implemented from scratch with clear interfaces.
4. **Ship with tests** — 80%+ code coverage enforced in CI. Every failure catalog
   entry has a regression test.

## Non-Goals

- This is **not** a production-ready library for direct deployment. It is a
  reference implementation and learning resource.
- We do **not** wrap existing frameworks. If you want LangChain, use LangChain.
- We do **not** provide hosted infrastructure. All components run locally.

## Success Metrics

| Metric | Target |
|--------|--------|
| Test coverage | ≥ 80% |
| Failure catalog entries | ≥ 8 |
| ADRs | ≥ 5 |
| CI green on Python 3.10–3.13 | Always |
| Time to first successful run | < 5 minutes |

## Stakeholders

- **Primary**: Engineers building RAG systems who need to understand failure modes
- **Secondary**: Open-source contributors interested in RAG best practices
- **Tertiary**: Educators and students studying retrieval systems
