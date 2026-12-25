from __future__ import annotations

from collections import defaultdict


def levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    previous = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current = [i + 1]
        for j, c2 in enumerate(s2):
            current.append(min(previous[j + 1] + 1, current[j] + 1, previous[j] + (c1 != c2)))
        previous = current
    return previous[-1]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def edit_distance_groups(kps: list[str], prefix_len: int = 3) -> list[list[str]]:
    """Paper B.1 stage 1: prefix groups + pairwise edit-distance clusters."""
    by_prefix: dict[str, list[str]] = defaultdict(list)
    leftovers: list[str] = []
    unique = []
    seen = set()
    for kp in kps:
        key = kp.strip()
        if key and key.lower() not in seen:
            seen.add(key.lower())
            unique.append(key)
    for kp in unique:
        if len(kp) >= prefix_len:
            by_prefix[kp.lower()[:prefix_len]].append(kp)
        else:
            leftovers.append(kp)
    uf = UnionFind()
    for kp in unique:
        uf.find(kp)
    for group in by_prefix.values():
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                limit = max(3, int(0.5 * max(len(a), len(b))))
                if levenshtein(a.lower(), b.lower()) <= limit:
                    uf.union(a, b)
    clusters: dict[str, list[str]] = defaultdict(list)
    for kp in unique:
        clusters[uf.find(kp)].append(kp)
    return [sorted(v) for v in clusters.values()]


def cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    keys = set(vec_a) | set(vec_b)
    if not keys:
        return 0.0
    dot = sum(vec_a.get(k, 0.0) * vec_b.get(k, 0.0) for k in keys)
    na = sum(v * v for v in vec_a.values()) ** 0.5
    nb = sum(v * v for v in vec_b.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def cooccurrence_groups(seed_kps: list[list[str]], threshold: float = 0.9) -> list[list[str]]:
    """Paper B.1 stage 2: merge KPs whose co-occurrence vectors exceed threshold."""
    kps = sorted({kp for group in seed_kps for kp in group})
    vectors: dict[str, dict[str, float]] = {kp: defaultdict(float) for kp in kps}
    for group in seed_kps:
        uniq = list(dict.fromkeys(group))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1 :]:
                vectors[a][b] += 1.0
                vectors[b][a] += 1.0
    uf = UnionFind()
    for kp in kps:
        uf.find(kp)
    for i, a in enumerate(kps):
        for b in kps[i + 1 :]:
            va = dict(vectors[a])
            vb = dict(vectors[b])
            va.pop(a, None)
            va.pop(b, None)
            vb.pop(a, None)
            vb.pop(b, None)
            if cosine(va, vb) >= threshold:
                uf.union(a, b)
    clusters: dict[str, list[str]] = defaultdict(list)
    for kp in kps:
        clusters[uf.find(kp)].append(kp)
    return [sorted(v) for v in clusters.values()]
