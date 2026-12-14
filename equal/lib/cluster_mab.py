"""K-means clustering + MAB DS scores for EQUAL."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from lib.embed import cosine


@dataclass
class ClusterState:
    cluster_id: int
    doc_indices: list[int]
    ot_hat: float = 0.5
    pulls: int = 0
    remaining: list[int] = field(default_factory=list)
    qa_vectors: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.remaining:
            self.remaining = list(self.doc_indices)


def kmeans(vectors: list[list[float]], k: int, *, seed: int = 0, iters: int = 20) -> list[int]:
    if not vectors:
        return []
    k = max(1, min(k, len(vectors)))
    rng = random.Random(seed)
    centroids = [list(vectors[i]) for i in rng.sample(range(len(vectors)), k)]
    assigns = [0] * len(vectors)
    for _ in range(iters):
        changed = False
        for i, vec in enumerate(vectors):
            best_j = max(range(k), key=lambda j: cosine(vec, centroids[j]))
            if best_j != assigns[i]:
                assigns[i] = best_j
                changed = True
        # recompute centroids
        buckets: list[list[list[float]]] = [[] for _ in range(k)]
        for i, a in enumerate(assigns):
            buckets[a].append(vectors[i])
        for j in range(k):
            if not buckets[j]:
                centroids[j] = list(vectors[rng.randrange(len(vectors))])
                continue
            dim = len(buckets[j][0])
            acc = [0.0] * dim
            for vec in buckets[j]:
                for d, v in enumerate(vec):
                    acc[d] += v
            n = float(len(buckets[j]))
            centroids[j] = [v / n for v in acc]
        if not changed:
            break
    return assigns


def build_clusters(assigns: list[int], n_clusters: int) -> list[ClusterState]:
    buckets: dict[int, list[int]] = {i: [] for i in range(n_clusters)}
    for idx, a in enumerate(assigns):
        buckets.setdefault(a, []).append(idx)
    clusters = []
    for cid, idxs in sorted(buckets.items()):
        if idxs:
            clusters.append(ClusterState(cluster_id=cid, doc_indices=idxs))
    return clusters


def ds_score(cluster: ClusterState, total_pulls: int) -> float:
    # Paper: DS = OT_hat + alpha * sqrt(2 ln(sum T) / T)
    # Use T+1 in denom to avoid div0; alpha = 1/(sumT+1)
    sum_t = max(total_pulls, 1)
    alpha = 1.0 / (sum_t + 1.0)
    t_j = max(cluster.pulls, 1)
    bonus = alpha * math.sqrt(2.0 * math.log(sum_t + 1.0) / t_j)
    # Prefer unexplored clusters: if never pulled, large bonus
    if cluster.pulls == 0:
        bonus = alpha * math.sqrt(2.0 * math.log(sum_t + 1.0)) + 0.25
    return cluster.ot_hat + bonus


def select_cluster(clusters: list[ClusterState], total_pulls: int) -> ClusterState:
    available = [c for c in clusters if c.remaining]
    if not available:
        raise RuntimeError("No clusters with remaining documents")
    return max(available, key=lambda c: ds_score(c, total_pulls))
