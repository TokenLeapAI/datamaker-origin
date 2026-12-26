"""Paper local/global diversity selection with token-cosine embedding stand-in."""

from __future__ import annotations

import math
from collections import Counter

from lib.parse import tokenize


def embed(text: str) -> dict[str, float]:
    counts = Counter(tokenize(text))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def local_diversity(sentences: list[str]) -> list[float]:
    embs = [embed(s) for s in sentences]
    n = len(sentences)
    if n <= 1:
        return [1.0] * n
    scores = []
    for i in range(n):
        sims = [cosine(embs[i], embs[j]) for j in range(n) if j != i]
        scores.append(1.0 - (sum(sims) / len(sims)))
    return scores


def min_max_norm(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo + 1e-8) for v in values]


def global_diversity(sentences: list[str]) -> list[float]:
    embs = [embed(s) for s in sentences]
    n = len(embs)
    if n <= 1:
        return [1.0] * n
    # Sum of L2-normalized embeddings, then Eq. 2.
    keys = set()
    for emb in embs:
        keys.update(emb)
    summed = {k: 0.0 for k in keys}
    for emb in embs:
        for k, v in emb.items():
            summed[k] += v
    scores = []
    for emb in embs:
        # e_s^T (g - e_s) = e_s·g - 1
        dot = sum(emb.get(k, 0.0) * summed.get(k, 0.0) for k in emb) - 1.0
        scores.append(1.0 - dot / (n - 1))
    return scores
