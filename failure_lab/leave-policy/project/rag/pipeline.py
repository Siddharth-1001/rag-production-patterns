import json

from rag.bm25 import rank

TEMPLATE = """Answer from the policies only. If they do not cover it, say you don't know.

{context}

Question: {question}
Answer:"""


def run(question, region=None):
    cfg = json.load(open("config.json"))
    hits = rank(question, json.load(open("index.json")))[: cfg["top_k"]]
    hits = [c for score, c in hits if score >= cfg["min_score"]]
    if region:
        hits = [c for c in hits if c["region"] == region]
    context = "\n\n".join(c["text"] for c in hits)
    return {
        "retrieved": [c["id"] for c in hits],
        "prompt": TEMPLATE.format(context=context, question=question),
    }
