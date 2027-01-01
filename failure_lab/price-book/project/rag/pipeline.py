import json

from rag.bm25 import rank

TEMPLATE = """Answer from the price book extracts only. Be helpful and confident.

{context}

Question: {question}
Answer:"""


def run(question, region=None):
    cfg = json.load(open("config.json"))
    hits = [c for _, c in rank(question, json.load(open("index.json")))[: cfg["top_k"]]]
    context = "\n\n".join(c["text"] for c in hits)
    return {
        "retrieved": [c["id"] for c in hits],
        "prompt": TEMPLATE.format(context=context, question=question),
    }
