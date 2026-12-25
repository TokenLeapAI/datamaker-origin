from __future__ import annotations

import random
from collections import defaultdict


H_VALUE = {"H1": 1, "H2": 2, "H3": 3, "H4": 4, "H5": 5}


class KPGraph:
    def __init__(self) -> None:
        self.edges: dict[str, dict[str, int]] = defaultdict(dict)
        self.phi: dict[str, list[str]] = defaultdict(list)
        self.seeds: dict[str, dict] = {}

    def add_seed(self, seed: dict) -> None:
        sid = seed["id"]
        self.seeds[sid] = seed
        kps = list(dict.fromkeys(seed.get("kp") or []))
        for kp in kps:
            if sid not in self.phi[kp]:
                self.phi[kp].append(sid)
            self.edges.setdefault(kp, {})
        for i, a in enumerate(kps):
            for b in kps[i + 1 :]:
                self.edges[a][b] = self.edges[a].get(b, 0) + 1
                self.edges[b][a] = self.edges[b].get(a, 0) + 1

    def nodes(self) -> list[str]:
        return sorted(self.phi)

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes(),
            "edges": {k: dict(v) for k, v in self.edges.items()},
            "phi": dict(self.phi),
            "n_nodes": len(self.phi),
            "n_edges": sum(len(v) for v in self.edges.values()) // 2,
        }


def _choice(rng: random.Random, items: list, weights: list[float] | None = None):
    if not items:
        return None
    if weights is None:
        return rng.choice(items)
    total = sum(weights)
    if total <= 0:
        return rng.choice(items)
    pick = rng.random() * total
    acc = 0.0
    for item, weight in zip(items, weights):
        acc += weight
        if pick <= acc:
            return item
    return items[-1]


def sample_start(graph: KPGraph, rng: random.Random, policy: str, discipline: str, difficulty: str) -> str | None:
    nodes = graph.nodes()
    if not nodes:
        return None
    matched = []
    for kp in nodes:
        for sid in graph.phi[kp]:
            seed = graph.seeds[sid]
            if seed.get("primary_discipline") == discipline and seed.get("H_label") == difficulty:
                matched.append(kp)
                break
    pool = matched or nodes
    if policy == "popularity":
        weights = [float(len(graph.phi[kp])) for kp in pool]
        return _choice(rng, pool, weights)
    return _choice(rng, pool)


def walk(graph: KPGraph, rng: random.Random, start: str, length: int, policy: str) -> list[str] | None:
    path = [start]
    current = start
    for _ in range(length - 1):
        neighbors = [n for n in graph.edges.get(current, {}) if n not in path]
        if not neighbors:
            return None
        if policy == "popularity":
            weights = [float(graph.edges[current][n]) for n in neighbors]
            nxt = _choice(rng, neighbors, weights)
        else:
            nxt = _choice(rng, neighbors)
        path.append(nxt)
        current = nxt
    return path


def pick_seed(graph: KPGraph, kp: str, discipline: str, difficulty: str, used: set[str]) -> dict | None:
    target = H_VALUE.get(difficulty, 3)
    candidates = [graph.seeds[sid] for sid in graph.phi.get(kp, []) if sid not in used]
    if not candidates:
        candidates = [graph.seeds[sid] for sid in graph.phi.get(kp, [])]
    if not candidates:
        return None
    subject = [s for s in candidates if s.get("primary_discipline") == discipline]
    pool = subject or candidates

    def key(seed: dict) -> tuple[int, str]:
        return (abs(H_VALUE.get(seed.get("H_label"), 3) - target), seed["id"])

    return sorted(pool, key=key)[0]


def sample_weighted_label(rng: random.Random, dist: dict[str, float]) -> str:
    labels = list(dist)
    weights = [float(dist[k]) for k in labels]
    return _choice(rng, labels, weights)
