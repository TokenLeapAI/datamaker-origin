from __future__ import annotations

import math
import re
from collections import Counter


def tokenize(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def embed_docs(docs: list[dict]) -> dict[str, Counter]:
    return {doc["id"]: tokenize(doc["content"]) for doc in docs}


def knn_graph(docs: list[dict], vectors: dict[str, Counter], k: int) -> dict[str, list[dict]]:
    graph = {}
    for doc in docs:
        scored = []
        for other in docs:
            if other["id"] == doc["id"]:
                continue
            scored.append({"id": other["id"], "score": cosine(vectors[doc["id"]], vectors[other["id"]])})
        scored.sort(key=lambda item: item["score"], reverse=True)
        graph[doc["id"]] = scored[:k]
    return graph


def aggregate_path(start_id: str, graph: dict[str, list[dict]], docs_by_id: dict[str, dict], max_docs: int = 3) -> list[dict]:
    path = [start_id]
    seen = {start_id}
    current = start_id
    while len(path) < max_docs:
        nxt = None
        for neighbor in graph.get(current, []):
            if neighbor["id"] not in seen:
                nxt = neighbor["id"]
                break
        if not nxt:
            break
        path.append(nxt)
        seen.add(nxt)
        current = nxt
    return [docs_by_id[doc_id] for doc_id in path]


def question_sim(a: str, b: str) -> float:
    return cosine(tokenize(a), tokenize(b))
