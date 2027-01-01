from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def equivalent(a: str, b: str, threshold: float) -> bool:
    if jaccard(a, b) >= threshold:
        return True
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa or not sb:
        return False
    shorter, longer = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    return shorter <= longer


def hashed_embedding(text: str, dim: int = 32) -> list[float]:
    vec = [0.0] * dim
    for tok in tokens(text):
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        vec[int(digest, 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(b), len(b[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def covariance(vectors: list[list[float]]) -> list[list[float]]:
    n = len(vectors)
    dim = len(vectors[0])
    mean = [sum(vec[j] for vec in vectors) / n for j in range(dim)]
    centered = [[vec[j] - mean[j] for j in range(dim)] for vec in vectors]
    # Official code uses torch.cov on K x D embeddings, treating samples as variables.
    # cov over sample axis: (K x D) @ (D x K) / (D-1)
    trans = [[centered[i][j] for i in range(n)] for j in range(dim)]
    cov = _matmul(centered, trans)
    denom = max(1, dim - 1)
    return [[cov[i][j] / denom for j in range(n)] for i in range(n)]


def _jacobi_eigenvalues(matrix: list[list[float]], iters: int = 40) -> list[float]:
    n = len(matrix)
    a = [row[:] for row in matrix]
    for _ in range(iters):
        p, q, best = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > best:
                    best = abs(a[i][j])
                    p, q = i, j
        if best < 1e-12:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        tau = (aqq - app) / (2.0 * apq) if apq else 0.0
        t = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau)) if tau else 1.0
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for k in range(n):
            if k in (p, q):
                continue
            aik, aiq = a[k][p], a[k][q]
            a[k][p] = a[p][k] = c * aik - s * aiq
            a[k][q] = a[q][k] = s * aik + c * aiq
        a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
    return [a[i][i] for i in range(n)]


def consistency_score(responses: list[str], alpha: float) -> float:
    if len(responses) < 2:
        return 1.0
    embeds = [hashed_embedding(text) for text in responses]
    cov = covariance(embeds)
    n = len(cov)
    for i in range(n):
        cov[i][i] += alpha
    evals = _jacobi_eigenvalues(cov)
    logs = [math.log(max(val, 1e-12)) for val in evals]
    return float(sum(logs) / n)


def semantic_score(cluster_ids: list[int], matches: list[bool]) -> float:
    if len(cluster_ids) != len(matches):
        raise ValueError("Expected one match decision per sampled answer")
    sizes = Counter(cluster_ids)
    votes = Counter(label for label, match in zip(cluster_ids, matches) if match)
    if not votes:
        return 0.001
    winner = max(votes, key=lambda label: (votes[label] / sizes[label], sizes[label]))
    return sizes[winner] / len(cluster_ids)


def cluster_responses(responses: list[str], threshold: float) -> list[int]:
    unique = list(dict.fromkeys(responses))
    parent = {text: text for text in unique}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, left in enumerate(unique):
        for right in unique[i + 1 :]:
            if equivalent(left, right, threshold):
                parent[find(right)] = find(left)
    roots = {}
    ids = []
    for text in responses:
        root = find(text) if text in parent else text
        if root not in roots:
            roots[root] = len(roots)
        ids.append(roots[root])
    return ids


def target_matches(target: str, responses: list[str], threshold: float) -> list[bool]:
    return [equivalent(target, resp, threshold) for resp in responses]
