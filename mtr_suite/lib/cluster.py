"""Greedy traversal clustering with TF-IDF cosine neighbors (FAISS stand-in)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from lib.curate import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class ClusterDoc:
    document_idx: int
    chunk_id: str
    source_id: str
    text: str


@dataclass(frozen=True)
class Cluster:
    cluster_idx: int
    ctxs: list[ClusterDoc]


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    docs_tokens = [_tokenize(text) for text in texts]
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))
    n_docs = max(len(texts), 1)
    vectors: list[dict[str, float]] = []
    for tokens in docs_tokens:
        tf = Counter(tokens)
        vec: dict[str, float] = {}
        length = max(len(tokens), 1)
        for term, count in tf.items():
            idf = math.log((1 + n_docs) / (1 + df[term])) + 1.0
            vec[term] = (count / length) * idf
        vectors.append(vec)
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for term, value in a.items():
        if term in b:
            dot += value * b[term]
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# Dense embeddings usually keep weak neighbors out of the path; with TF-IDF
# on tiny fixtures we reject near-zero edges so clusters stay topically coherent.
MIN_NEIGHBOR_SIM = 0.15


def build_neighbor_lists(
    chunks: list[Chunk],
    *,
    topk: int,
    min_sim: float = MIN_NEIGHBOR_SIM,
) -> list[list[int]]:
    """Return per-doc neighbor indices sorted by descending cosine similarity."""
    vectors = _tfidf_vectors([chunk.text for chunk in chunks])
    n = len(chunks)
    neighbors: list[list[int]] = []
    for i in range(n):
        scored: list[tuple[float, int]] = []
        for j in range(n):
            if i == j:
                continue
            sim = _cosine(vectors[i], vectors[j])
            if sim < min_sim:
                continue
            scored.append((sim, j))
        scored.sort(key=lambda row: row[0], reverse=True)
        neighbors.append([idx for _, idx in scored[:topk]])
    return neighbors


def greedy_traversal_cluster(
    chunks: list[Chunk],
    *,
    cluster_size: int,
    max_clusters: int,
    topk: int | None = None,
) -> list[Cluster]:
    """
    Paper embedding/cluster.py `sort_class`: walk nearest unvisited neighbors
    until each cluster reaches `cluster_size`, then start a new cluster.
    """
    if not chunks:
        return []
    if len(chunks) < cluster_size:
        raise ValueError(
            f"Need at least cluster_size={cluster_size} chunks; got {len(chunks)}"
        )

    k = topk if topk is not None else max(cluster_size * 4, 8)
    knns = build_neighbor_lists(chunks, topk=min(k, len(chunks) - 1))

    unseen = set(range(len(chunks)))
    seen: set[int] = set()
    cluster2docs: dict[int, list[int]] = defaultdict(list)

    # Deterministic start: lowest remaining index (stable for fixtures).
    cluster_id = 0
    cur = min(unseen)
    unseen.remove(cur)
    seen.add(cur)
    cluster2docs[cluster_id].append(cur)
    cur_len = 1

    while unseen:
        next_doc = None
        if cur_len < cluster_size:
            for cand in knns[cur]:
                if cand not in seen:
                    next_doc = cand
                    break
        if next_doc is None or cur_len >= cluster_size:
            if len([c for c, docs in cluster2docs.items() if len(docs) >= cluster_size]) >= max_clusters:
                break
            cur = min(unseen)
            unseen.remove(cur)
            seen.add(cur)
            cluster_id += 1
            cluster2docs[cluster_id].append(cur)
            cur_len = 1
            continue

        unseen.discard(next_doc)
        seen.add(next_doc)
        cluster2docs[cluster_id].append(next_doc)
        cur = next_doc
        cur_len += 1

    clusters: list[Cluster] = []
    for cid, doc_indices in sorted(cluster2docs.items()):
        if len(doc_indices) < cluster_size:
            continue
        selected = doc_indices[:cluster_size]
        ctxs = [
            ClusterDoc(
                document_idx=idx,
                chunk_id=chunks[idx].chunk_id,
                source_id=chunks[idx].source_id,
                text=chunks[idx].text,
            )
            for idx in selected
        ]
        clusters.append(Cluster(cluster_idx=cid, ctxs=ctxs))
        if len(clusters) >= max_clusters:
            break
    return clusters
