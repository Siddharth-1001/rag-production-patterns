# Failure Catalog Entry Template

Copy this file to `failure_catalog/NNN_short_name.md` and fill in every section.
The `NNN` is the next available catalog number (e.g. `009`).

---

# FC-NNN: [Short Descriptive Name]

**ID:** FC-NNN
**Severity:** Critical | High | Medium | Low
**Component:** chunking | retrieval | evaluation | pipeline | indexing

## What Breaks

*1–2 sentence plain English description of the failure. What does the user see?
What goes wrong at runtime or in production?*

## Root Cause

*Technical explanation of WHY this happens. Reference the specific code path,
algorithm property, or API behaviour that causes the failure.*

## Reproduction

```python
# Minimal, runnable code that demonstrates the failure.
# Must run without modification in a clean Python 3.10+ environment.
# Use mock data — never real customer data.

from src.chunking.fixed import FixedChunker  # replace with relevant import

# ... minimal reproduction code ...
print("This should fail / produce the wrong output:")
```

## Detection

*How to detect this in a running system. Provide at least one of:*
- *A metric or RAGAS score that indicates the failure*
- *A log signal or observable symptom*
- *A canary test that will catch it in CI*

## Fix / Mitigation

*Concrete code change or configuration change to resolve the failure.
Include a before/after code snippet where relevant.*

```python
# Fixed version:
```

## Real-World Context

*Anonymised description of a real system where this failure was observed.
Follow the anonymisation rules in the Contribution Guide (Section 5.3):*
- *No company names, product names, or identifiable system names*
- *Use generic descriptions: "a B2B SaaS document search system"*
- *Replace all real document content with synthetic examples*

---

## Checklist Before Submitting

- [ ] Reproduction code runs end-to-end in a clean venv
- [ ] Real-World Context is fully anonymised
- [ ] A regression test exists at `tests/failure_catalog/test_fc_NNN.py`
- [ ] The test FAILS before the documented fix and PASSES after
- [ ] PR description links to this entry's GitHub issue
