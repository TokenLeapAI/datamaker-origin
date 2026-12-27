from __future__ import annotations

import hashlib
import math
import re


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def hashed_embedding(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    for tok in (text or "").lower().split():
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def top_k(query: str, docs: list[dict], k: int) -> list[dict]:
    q_tokens = tokenize(query)
    q_vec = hashed_embedding(query)
    scored = []
    for doc in docs:
        title = str(doc.get("title") or "")
        text = f"{title} {doc.get('text', '')}"
        title_hit = 2.0 if query.lower() in title.lower() or title.lower() in query.lower() else 0.0
        overlap = len(q_tokens & tokenize(text)) / max(1, len(q_tokens))
        score = title_hit + overlap + 0.1 * cosine(q_vec, hashed_embedding(text))
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[: max(1, k)]]
