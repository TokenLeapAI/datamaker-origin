from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict


def hashed_vec(text: str, dim: int = 32) -> list[float]:
    vec = [0.0] * dim
    for tok in (text or "").lower().split():
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        vec[int(digest, 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans_concepts(concepts: list[str], k: int, seed: int = 42) -> list[str]:
    unique = []
    seen = set()
    for concept in concepts:
        key = concept.strip()
        if key and key.lower() not in seen:
            seen.add(key.lower())
            unique.append(key)
    if not unique:
        return []
    k = max(1, min(k, len(unique)))
    vecs = [hashed_vec(item) for item in unique]
    centers = [vecs[i % len(vecs)][:] for i in range(k)]
    labels = [0] * len(unique)
    for _ in range(8):
        for i, vec in enumerate(vecs):
            labels[i] = min(range(k), key=lambda c: dist(vec, centers[c]))
        for c in range(k):
            members = [vecs[i] for i, lab in enumerate(labels) if lab == c]
            if not members:
                continue
            centers[c] = [sum(col) / len(members) for col in zip(*members)]
    freq = Counter(item.lower() for item in concepts)
    reps = []
    clusters = defaultdict(list)
    for i, lab in enumerate(labels):
        clusters[lab].append(i)

    def concept_tokens(text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}

    def too_close(candidate: str) -> bool:
        cand = concept_tokens(candidate)
        for prev in reps:
            prev_toks = concept_tokens(prev)
            if not cand or not prev_toks:
                continue
            if len(cand & prev_toks) / len(cand | prev_toks) >= 0.4:
                return True
        return False

    for lab in sorted(clusters):
        idxs = sorted(clusters[lab], key=lambda i: (dist(vecs[i], centers[lab]), -freq[unique[i].lower()]))
        chosen = next((unique[i] for i in idxs if not too_close(unique[i])), unique[idxs[0]])
        reps.append(chosen)
    if len(set(reps)) < len(reps):
        reps = list(dict.fromkeys(reps))
    return reps
