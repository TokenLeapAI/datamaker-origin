from __future__ import annotations

import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def embed(text: str) -> dict[str, float]:
    counts = Counter(tokenize(text))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def greedy_dedup(rows: list[dict], *, retention: float, threshold: float) -> tuple[list[dict], list[dict], list[dict]]:
    n = len(rows)
    vecs = [embed(row.get("instruction", "")) for row in rows]
    pairs = []
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            score = cosine(vecs[i], vecs[j])
            if score > threshold:
                pairs.append({"i": i, "j": j, "score": score, "id_i": rows[i]["id"], "id_j": rows[j]["id"]})
                counts[i] += 1
                counts[j] += 1
    n_remove = max(0, n - int(n * retention))
    ranked = sorted(range(n), key=lambda idx: (-counts[idx], idx))
    remove_idx = set()
    for idx in ranked:
        if len(remove_idx) >= n_remove:
            break
        if counts[idx] <= 0:
            break
        remove_idx.add(idx)
    kept, dropped = [], []
    for i, row in enumerate(rows):
        item = dict(row)
        item["dup_connections"] = counts[i]
        (dropped if i in remove_idx else kept).append(item)
    return kept, dropped, pairs
