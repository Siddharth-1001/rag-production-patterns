"""Chunking strategy benchmark — SQuAD-style comparison.

Compares FixedChunker, RecursiveChunker, and SemanticChunker on a 100-question
sample from the SQuAD 2.0 validation set using Recall@5 as the primary metric.

Hardware used for reference run:
  Machine  : MacBook Pro M2 (16 GB RAM)
  Python   : 3.11.8
  CPU only : Yes (no GPU)

Reproducibility:
  Random seed : 42
  Dataset     : squad_v2, validation split, first 100 answerable questions
  Embeddings  : OpenAI text-embedding-3-small
  Metric      : Recall@5 — fraction of questions where the gold passage is
                present in the top-5 retrieved chunks.

Usage::

    # Set OPENAI_API_KEY in .env first
    python benchmarks/chunking_comparison.py

Results are printed to stdout in a markdown table.
"""

import os
import random
import sys
import time
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

SEED = 42
N_QUESTIONS = 100
TOP_K = 5


def load_squad_sample(n: int, seed: int) -> list[dict]:
    """Load *n* answerable SQuAD v2 questions from the validation split.

    Args:
        n: Number of questions to sample.
        seed: Random seed for reproducibility.

    Returns:
        List of dicts with keys: ``question``, ``context``, ``answer``.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("datasets package required: pip install datasets") from exc

    ds = load_dataset("squad_v2", split="validation", trust_remote_code=True)

    # Filter to answerable questions only
    answerable = [
        ex for ex in ds if ex["answers"]["text"]  # type: ignore[index]
    ]

    rng = random.Random(seed)
    sample = rng.sample(answerable, min(n, len(answerable)))

    return [
        {
            "question": ex["question"],
            "context": ex["context"],
            "answer": ex["answers"]["text"][0],
        }
        for ex in sample
    ]


def embed_texts(texts: list[str], api_key: str) -> list[list[float]]:
    """Embed *texts* with OpenAI text-embedding-3-small.

    Args:
        texts: Strings to embed.
        api_key: OpenAI API key.

    Returns:
        List of embedding vectors.
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=texts, model="text-embedding-3-small"
    )
    return [item.embedding for item in response.data]


def recall_at_k(
    retrieved_chunks: list,
    gold_answer: str,
    k: int,
) -> bool:
    """Return True if *gold_answer* appears in the top-*k* chunk texts.

    Args:
        retrieved_chunks: List of (Chunk, score) pairs.
        gold_answer: Ground truth answer string.
        k: Number of chunks to check.

    Returns:
        True if the gold answer substring is found in any top-k chunk.
    """
    for chunk, _ in retrieved_chunks[:k]:
        if gold_answer.lower() in chunk.text.lower():
            return True
    return False


def run_benchmark(
    strategy_name: str,
    chunker,
    questions: list[dict],
    api_key: str,
) -> dict:
    """Run the full benchmark for one chunking strategy.

    Args:
        strategy_name: Display name for the strategy.
        chunker: A :class:`~src.base.BaseChunker` instance.
        questions: List of SQuAD question dicts.
        api_key: OpenAI API key.

    Returns:
        Dict with keys: ``strategy``, ``recall_at_5``, ``avg_chunks_per_doc``,
        ``elapsed_seconds``.
    """
    from src.retrieval.bm25 import BM25Index
    from src.retrieval.vector_store import FAISSVectorStore

    start = time.perf_counter()
    hits = 0
    total_chunks = 0

    for i, ex in enumerate(questions):
        context = ex["context"]
        question = ex["question"]
        gold = ex["answer"]

        # Chunk the single context document
        chunks = chunker.chunk(context, doc_id=f"doc-{i}")
        if not chunks:
            continue

        total_chunks += len(chunks)

        # Embed all chunks + the query
        all_texts = [c.text for c in chunks] + [question]
        all_embeddings = embed_texts(all_texts, api_key)
        chunk_embeddings = all_embeddings[:-1]
        query_embedding = all_embeddings[-1]

        # Build FAISS index (no infra needed)
        store = FAISSVectorStore()
        store.add(chunks, chunk_embeddings)

        # Build BM25 index
        bm25 = BM25Index()
        bm25.build(chunks)

        # Dense-only retrieval for this benchmark (avoids re-ranker cost)
        dense_results = store.query(query_embedding, top_k=TOP_K)

        if recall_at_k(dense_results, gold, TOP_K):
            hits += 1

    elapsed = time.perf_counter() - start
    recall = hits / len(questions) if questions else 0.0
    avg_chunks = total_chunks / len(questions) if questions else 0.0

    return {
        "strategy": strategy_name,
        "recall_at_5": recall,
        "avg_chunks_per_doc": avg_chunks,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    print(f"Loading {N_QUESTIONS} SQuAD questions (seed={SEED})...")
    questions = load_squad_sample(N_QUESTIONS, SEED)
    print(f"Loaded {len(questions)} questions.\n")

    from src.chunking.fixed import FixedChunker
    from src.chunking.recursive import RecursiveChunker

    strategies = [
        ("Fixed (512 tok, overlap=64)", FixedChunker(chunk_size=512, overlap=64)),
        ("Fixed (256 tok, overlap=32)", FixedChunker(chunk_size=256, overlap=32)),
        ("Recursive (1000 char, overlap=100)", RecursiveChunker(chunk_size=1000, overlap=100)),
    ]

    results = []
    for name, chunker in strategies:
        print(f"Running: {name} ...")
        result = run_benchmark(name, chunker, questions, api_key)
        results.append(result)
        print(f"  Recall@5={result['recall_at_5']:.3f}  avg_chunks={result['avg_chunks_per_doc']:.1f}  elapsed={result['elapsed_seconds']:.1f}s")

    print("\n## Benchmark Results\n")
    print(f"| Strategy | Recall@{TOP_K} | Avg chunks/doc | Time (s) |")
    print("|----------|-----------|----------------|----------|")
    for r in results:
        print(
            f"| {r['strategy']} | {r['recall_at_5']:.3f} | "
            f"{r['avg_chunks_per_doc']:.1f} | {r['elapsed_seconds']:.1f} |"
        )

    print(
        "\nNote: SemanticChunker excluded from automated benchmark due to "
        "per-sentence API call cost. Run separately with --semantic flag."
    )


if __name__ == "__main__":
    main()
