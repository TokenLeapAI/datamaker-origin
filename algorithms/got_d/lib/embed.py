from __future__ import annotations
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def build_vocab(texts: list[str], max_vocab: int = 256) -> list[str]:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(tokenize(t))
    return [w for w, _ in counts.most_common(max_vocab)]


def embed(text: str, vocab: list[str]) -> list[float]:
    idx = {w: i for i, w in enumerate(vocab)}
    vec = [0.0] * len(vocab)
    toks = tokenize(text)
    if not toks or not vocab:
        return vec
    c = Counter(toks)
    for w, n in c.items():
        if w in idx:
            vec[idx[w]] = float(n) / len(toks)
    return vec


def l2(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def mean_dist_to_targets(cand: list[float], targets: list[list[float]]) -> float:
    if not targets:
        return 0.0
    return sum(l2(cand, t) for t in targets) / len(targets)
