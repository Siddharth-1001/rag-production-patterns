import json
import re

from rag.bm25 import rank

TEMPLATE = """Answer the operator from the guides only.

{context}

Question: {question}
Answer:"""


def index_tokens(text):
    # keep codes such as E-104 whole
    return re.findall(r"[a-z]+-[0-9]+|[a-z0-9]+", text.lower())


def clean_query(text):
    # operators type on tablets, so drop stray punctuation
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def run(question, region=None):
    cfg = json.load(open("config.json"))
    ranked = rank(question, json.load(open("index.json")), index_tokens, clean_query)
    hits = [c for _, c in ranked[: cfg["top_k"]]]
    context = "\n\n".join(c["text"] for c in hits)
    return {
        "retrieved": [c["id"] for c in hits],
        "prompt": TEMPLATE.format(context=context, question=question),
    }
