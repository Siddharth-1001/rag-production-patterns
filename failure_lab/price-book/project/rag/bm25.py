"""Keyword index (BM25). Same interface as the hosted vector store we use in production."""
import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rank(query, chunks, tokenize=tokens, query_tokenize=None):
    """Return [(score, chunk)] best first."""
    q = (query_tokenize or tokenize)(query)
    docs = [Counter(tokenize(c["text"])) for c in chunks]
    if not docs:
        return []
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    scored = []
    for d, c in zip(docs, chunks):
        n = sum(d.values())
        s = 0.0
        for t in q:
            if t in d:
                df = sum(1 for x in docs if t in x)
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                s += idf * d[t] * 2.5 / (d[t] + 1.5 * (0.25 + 0.75 * n / avg))
        if s > 0:
            scored.append((s, c))
    return sorted(scored, key=lambda x: (-x[0], x[1]["id"]))
