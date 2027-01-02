"""RAGAS evaluation harness.

Wraps the ``ragas`` library to produce a standardised metrics report for any
retrieval pipeline.  All benchmark runs should use this harness so that results
are directly comparable across chunking strategies and retrieval configurations.

RAGAS Metrics
-------------
Metric              | What it measures
--------------------|------------------------------------------------------
faithfulness        | Answer grounded in retrieved context (hallucination guard)
answer_relevancy    | Answer actually addresses the question
context_precision   | Retrieved chunks are useful (not just plausible)
context_recall      | All necessary context was retrieved

See: https://docs.ragas.io/en/stable/concepts/metrics/
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalSample:
    """A single evaluation sample.

    Attributes:
        question: The user question.
        answer: The generated answer from the RAG pipeline.
        contexts: List of retrieved chunk texts used to generate the answer.
        ground_truth: Reference answer (required for context_recall and
            answer_relevancy scoring).
    """

    question: str
    answer: str
    contexts: list[str]
    ground_truth: str = ""


@dataclass
class EvalReport:
    """Aggregated RAGAS metrics over a set of :class:`EvalSample` objects.

    Attributes:
        faithfulness: Mean faithfulness score [0, 1].
        answer_relevancy: Mean answer relevancy score [0, 1].
        context_precision: Mean context precision score [0, 1].
        context_recall: Mean context recall score [0, 1] (requires ground_truth).
        raw: Full RAGAS dataset / dict for further inspection.
    """

    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    raw: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"EvalReport(\n"
            f"  faithfulness      = {self.faithfulness:.3f}\n"
            f"  answer_relevancy  = {self.answer_relevancy:.3f}\n"
            f"  context_precision = {self.context_precision:.3f}\n"
            f"  context_recall    = {self.context_recall:.3f}\n"
            f")"
        )


class RAGASHarness:
    """Evaluation harness that wraps ``ragas`` for reproducible benchmark runs.

    Requires ``OPENAI_API_KEY`` in the environment (used by RAGAS internally
    for LLM-based metrics).

    Args:
        llm_model: OpenAI model used by RAGAS for LLM-based scoring.
            Defaults to ``"gpt-4o-mini"`` (cheap and fast).

    Example::

        harness = RAGASHarness()
        report = harness.evaluate(samples)
        print(report)
    """

    def __init__(self, llm_model: str = "gpt-4o-mini") -> None:
        self.llm_model = llm_model
        self._check_api_key()

    def _check_api_key(self) -> None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is required for RAGAS evaluation. "
                "Set it in your .env file."
            )

    def evaluate(self, samples: list[EvalSample]) -> EvalReport:
        """Run RAGAS evaluation over *samples*.

        Args:
            samples: List of question/answer/context/ground-truth tuples.

        Returns:
            :class:`EvalReport` with mean scores across all samples.

        Raises:
            ImportError: If ``ragas`` or ``datasets`` are not installed.
            ValueError: If *samples* is empty.
        """
        if not samples:
            raise ValueError("Cannot evaluate an empty sample list.")

        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError as exc:
            raise ImportError(
                "ragas and datasets packages are required. "
                "Install with: pip install ragas datasets"
            ) from exc

        data = {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
            "ground_truth": [s.ground_truth for s in samples],
        }
        dataset = Dataset.from_dict(data)

        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        result = evaluate(dataset, metrics=metrics)

        result_dict = result.to_pandas().mean(numeric_only=True).to_dict()

        return EvalReport(
            faithfulness=result_dict.get("faithfulness", 0.0),
            answer_relevancy=result_dict.get("answer_relevancy", 0.0),
            context_precision=result_dict.get("context_precision", 0.0),
            context_recall=result_dict.get("context_recall", 0.0),
            raw=result_dict,
        )
