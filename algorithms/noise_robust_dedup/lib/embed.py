from __future__ import annotations
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())

def build_vocab(texts: list[str], max_vocab: int = 512) -> list[str]:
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
            vec[idx[w]] = float(n)
    # L2 normalize
    nrm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / nrm for x in vec]

def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
