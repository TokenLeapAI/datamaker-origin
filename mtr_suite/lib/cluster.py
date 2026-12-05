"""Greedy traversal clustering with online dense embeddings + FAISS neighbors."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import faiss
import numpy as np

from lib.curate import Chunk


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


def _as_normalized_matrix(embeddings: list[list[float]]) -> np.ndarray:
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D matrix; got shape {mat.shape}")
    if mat.shape[0] == 0:
        raise ValueError("Embeddings must be non-empty")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return mat / norms


def build_neighbor_lists(
    embeddings: list[list[float]],
    *,
    topk: int,
    min_sim: float = 0.0,
) -> list[list[int]]:
    """Return per-doc neighbor indices via FAISS IndexFlatIP (cosine on L2-normalized vectors)."""
    if topk < 1:
        raise ValueError(f"topk must be >= 1; got {topk}")
    mat = _as_normalized_matrix(embeddings)
    n, dim = mat.shape
    if n == 1:
        return [[]]

    index = faiss.IndexFlatIP(dim)
    index.add(mat)

    search_k = min(topk + 1, n)  # +1 to allow dropping the self-hit
    scores, indices = index.search(mat, search_k)

    neighbors: list[list[int]] = []
    for i in range(n):
        row: list[int] = []
        for score, j in zip(scores[i], indices[i]):
            j_int = int(j)
            if j_int < 0 or j_int == i:
                continue
            if float(score) < min_sim:
                continue
            row.append(j_int)
            if len(row) >= topk:
                break
        neighbors.append(row)
    return neighbors


def greedy_traversal_cluster(
    chunks: list[Chunk],
    embeddings: list[list[float]],
    *,
    cluster_size: int,
    max_clusters: int,
    topk: int | None = None,
    min_sim: float = 0.0,
) -> list[Cluster]:
    """
    Paper embedding/cluster.py `sort_class`: walk nearest unvisited neighbors
    until each cluster reaches `cluster_size`, then start a new cluster.

    ``embeddings`` must align 1:1 with ``chunks`` (same order / length).
    """
    if not chunks:
        return []
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"embeddings length {len(embeddings)} != chunks length {len(chunks)}"
        )
    if len(chunks) < cluster_size:
        raise ValueError(
            f"Need at least cluster_size={cluster_size} chunks; got {len(chunks)}"
        )

    k = topk if topk is not None else max(cluster_size * 4, 8)
    knns = build_neighbor_lists(
        embeddings,
        topk=min(k, len(chunks) - 1),
        min_sim=min_sim,
    )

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
