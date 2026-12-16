"""TF-IDF stand-in embeddings + greedy OT for EQUAL (no BGE download)."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TfidfSpace:
    def __init__(self, documents: list[str]) -> None:
        self.docs_tokens = [tokenize(d) for d in documents]
        df: Counter[str] = Counter()
        for toks in self.docs_tokens:
            for term in set(toks):
                df[term] += 1
        n = max(len(documents), 1)
        self.idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in df}
        self.vocab = sorted(self.idf)

    def vectorize(self, text: str) -> list[float]:
        toks = tokenize(text)
        if not toks:
            return [0.0] * len(self.vocab)
        tf = Counter(toks)
        total = float(len(toks))
        vec = []
        for term in self.vocab:
            weight = (tf[term] / total) * self.idf.get(term, 0.0)
            vec.append(weight)
        return _l2_normalize(vec)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def average_vectors(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        for i, v in enumerate(vec):
            acc[i] += v
    n = float(len(vectors))
    return _l2_normalize([v / n for v in acc])


def greedy_ot_cost(source: list[list[float]], target: list[list[float]]) -> float:
    """Stand-in OT: mean min cost (1-cosine) from each source to best target."""
    if not source or not target:
        return 1.0
    costs: list[float] = []
    for s in source:
        best = min(1.0 - cosine(s, t) for t in target)
        costs.append(best)
    return sum(costs) / len(costs)


def ot_similarity(source: list[list[float]], target: list[list[float]]) -> float:
    """Higher is better (paper DS uses OT̂ as reward closer to reference)."""
    return 1.0 - greedy_ot_cost(source, target)
