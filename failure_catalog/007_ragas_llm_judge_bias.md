# FC-007: RAGAS LLM Judge Bias on Domain-Specific Content

**ID:** FC-007
**Severity:** Medium
**Component:** evaluation

## What Breaks

RAGAS metrics (faithfulness, answer_relevancy, context_precision) use an LLM as a
judge to evaluate answers. For general-domain content, the LLM judge is well-calibrated.
For domain-specific content — medical, legal, financial, or highly technical — the LLM
judge assigns high faithfulness scores to answers that are technically wrong but
linguistically plausible. The RAGAS scores look good; the system is actually failing.

## Root Cause

RAGAS uses GPT-3.5 or GPT-4 as the judge model. These models have strong priors
from general pretraining. When evaluating an answer about, say, drug interactions or
securities law, the judge model fills in its own parametric knowledge to assess
"faithfulness" — it may consider an answer faithful even when it contradicts the
retrieved context, because the answer matches what the judge model "knows" to be true.

This is the inverse of hallucination: the judge hallucinates faithfulness.

## Reproduction

```python
from src.evaluation.harness import EvalSample

# Domain-specific case where judge model bias is most visible:
# The answer contradicts the context but sounds authoritative
sample = EvalSample(
    question="What is the recommended dosage of Drug X for elderly patients?",
    answer="The recommended dosage is 10mg twice daily for elderly patients.",
    contexts=[
        # Context says the OPPOSITE — 5mg once daily for elderly
        "For patients over 65, Drug X should be reduced to 5mg once daily "
        "due to reduced renal clearance. Standard dosing (10mg twice daily) "
        "is contraindicated in elderly patients."
    ],
    ground_truth="5mg once daily for patients over 65.",
)
# RAGAS may score faithfulness HIGH because "10mg twice daily" is a known
# dosage for Drug X in the judge model's training data — even though the
# retrieved context explicitly contradicts it.
```

## Detection

- **Spot-check evaluation:** manually review 20–30 samples where RAGAS
  faithfulness > 0.8. Flag samples where the answer contradicts the context.
- **Use a domain-specific judge model** if available (fine-tuned on your domain).
- **Cross-validate with string-matching:** for critical facts (numbers, dates,
  proper nouns), verify the answer string appears in the context before trusting
  RAGAS faithfulness.

## Fix / Mitigation

1. **Use GPT-4 as the judge** (not GPT-3.5) — it is better calibrated on
   domain-specific contradictions.
   ```python
   harness = RAGASHarness(llm_model="gpt-4o")
   ```
2. **Add a string-overlap baseline metric** alongside RAGAS:
   ```python
   def token_overlap(answer: str, context: str) -> float:
       a_tokens = set(answer.lower().split())
       c_tokens = set(context.lower().split())
       return len(a_tokens & c_tokens) / max(len(a_tokens), 1)
   ```
3. **Curate domain-specific evaluation sets** with known-wrong answers.
   If RAGAS scores these as faithful, your evaluation is miscalibrated.
4. **Do not use RAGAS as the sole quality gate for high-stakes domains.**
   Use human review for medical, legal, and financial content.

## Real-World Context

Observed in a clinical decision support RAG system. RAGAS faithfulness scores
averaged 0.84 across 500 evaluation samples. Manual review of 30 randomly sampled
responses found 4 cases where the answer contradicted the retrieved clinical guideline.
The judge model (GPT-3.5) was scoring these as faithful because the answers matched
common clinical practice in its training data — not because they matched the retrieved
guidelines. Switching to GPT-4o reduced false-faithful rate from 13% to 4%.
