import json

from rag.bm25 import rank
from rag.prompt import build_prompt


def run(question, region=None):
    cfg = json.load(open("config.json"))
    chunks = json.load(open("index.json"))
    hits = [c for _, c in rank(question, chunks)[: cfg["top_k"]]]
    return {
        "retrieved": [c["id"] for c in hits],
        "prompt": build_prompt(question, hits, cfg["max_context_chars"]),
    }
