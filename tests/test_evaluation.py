"""RAGASHarness, with the scoring call replaced so that no API is used."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.evaluation import EvalSample, RAGASHarness

SAMPLES = [
    EvalSample("When is a refund paid?", "In 30 days", ["Paid in 30 days"], "30 days"),
    EvalSample("Who books leave?", "The manager", ["Ask your manager"], "You do"),
]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> RAGASHarness:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return RAGASHarness()


def test_report_averages_each_metric(
    harness: RAGASHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_evaluate(dataset, metrics):  # noqa: ANN001, ANN202
        # Like ragas, return the questions and contexts next to the scores.
        frame = pd.DataFrame(dataset.to_dict())
        for n, metric in enumerate(metrics):
            frame[metric.name] = [1.0, n / 10]
        return SimpleNamespace(to_pandas=lambda: frame)

    monkeypatch.setattr("ragas.evaluate", fake_evaluate)
    report = harness.evaluate(SAMPLES)

    assert report.faithfulness == pytest.approx(0.5)
    assert report.answer_relevancy == pytest.approx(0.55)
    assert report.context_precision == pytest.approx(0.6)
    assert report.context_recall == pytest.approx(0.65)
    assert "faithfulness      = 0.500" in str(report)


def test_empty_samples_are_rejected(harness: RAGASHarness) -> None:
    with pytest.raises(ValueError, match="empty"):
        harness.evaluate([])


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        RAGASHarness()
