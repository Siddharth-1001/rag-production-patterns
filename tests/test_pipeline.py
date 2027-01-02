"""RAGPipeline end to end, with OpenAI and the re-ranker model replaced by fakes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.chunking import RecursiveChunker
from src.document_loader import Document
from src.pipeline import RAGPipeline
from src.retrieval.vector_store import FAISSVectorStore

WORDS = ["refund", "router", "holiday"]
TEXTS = {
    "refunds": "A refund is paid within thirty days.",
    "devices": "Restart the router before you call support.",
    "leave": "Book a holiday with your manager.",
}


def count_words(text: str) -> list[float]:
    return [float(text.lower().count(w)) for w in WORDS]


class FakeOpenAI:
    def __init__(self, api_key: str) -> None:
        self.embeddings = SimpleNamespace(create=self.create)

    def create(self, input: list[str], model: str) -> SimpleNamespace:  # noqa: A002
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=count_words(t)) for t in input]
        )


class FakeCrossEncoder:
    def __init__(self, model_name: str) -> None:
        pass

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([np.dot(count_words(q), count_words(t)) for q, t in pairs])


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> RAGPipeline:
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeCrossEncoder)
    return RAGPipeline(
        chunker=RecursiveChunker(chunk_size=200, overlap=0),
        vector_store=FAISSVectorStore(dimension=len(WORDS)),
        openai_api_key="test-key",
    )


@pytest.mark.parametrize(
    ("question", "doc_id"),
    [
        ("When is my refund paid?", "refunds"),
        ("My router is down", "devices"),
        ("How do I book a holiday?", "leave"),
    ],
)
def test_query_returns_the_right_document_first(
    pipeline: RAGPipeline, question: str, doc_id: str
) -> None:
    pipeline.ingest(TEXTS)
    results = pipeline.query(question, top_k=2)
    assert len(results) == 2
    assert results[0][0].doc_id == doc_id


def test_second_ingest_keeps_earlier_documents(pipeline: RAGPipeline) -> None:
    pipeline.ingest({"refunds": TEXTS["refunds"]})
    pipeline.ingest_documents([Document(text=TEXTS["devices"], doc_id="devices")])
    assert pipeline.query("refund", top_k=1)[0][0].doc_id == "refunds"
    assert pipeline.query("router", top_k=1)[0][0].doc_id == "devices"


def test_query_before_ingest_and_after_reset_fails(pipeline: RAGPipeline) -> None:
    with pytest.raises(RuntimeError, match="no indexed documents"):
        pipeline.query("refund")
    pipeline.ingest(TEXTS)
    pipeline.reset()
    with pytest.raises(RuntimeError, match="no indexed documents"):
        pipeline.query("refund")


def test_ingest_without_text_indexes_nothing(pipeline: RAGPipeline) -> None:
    pipeline.ingest({})
    with pytest.raises(RuntimeError, match="no indexed documents"):
        pipeline.query("refund")


def test_ingest_rejects_an_oversized_batch(
    pipeline: RAGPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.pipeline._MAX_INGEST_BATCH", 2)
    with pytest.raises(ValueError, match="exceeds maximum"):
        pipeline.ingest(TEXTS)


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key is required"):
        RAGPipeline()
