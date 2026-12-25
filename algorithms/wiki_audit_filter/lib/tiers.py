"""k-means quality tiers on remaining document/character rates."""

from __future__ import annotations

import random


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def kmeans(points: list[tuple[float, float]], k: int, iters: int, seed: int) -> list[int]:
    if not points:
        return []
    k = max(1, min(k, len(points)))
    rng = random.Random(seed)
    centers = [points[i] for i in rng.sample(range(len(points)), k)]
    labels = [0] * len(points)
    for _ in range(max(1, iters)):
        for i, point in enumerate(points):
            labels[i] = min(range(k), key=lambda c: _dist(point, centers[c]))
        new_centers = []
        for c in range(k):
            members = [points[i] for i, lab in enumerate(labels) if lab == c]
            if not members:
                new_centers.append(centers[c])
            else:
                new_centers.append(
                    (
                        sum(p[0] for p in members) / len(members),
                        sum(p[1] for p in members) / len(members),
                    )
                )
        if new_centers == centers:
            break
        centers = new_centers
    return labels


def assign_tiers(edition_rows: list[dict], k: int, iters: int, seed: int) -> dict[str, int]:
    points = [
        (float(row["pct_remaining_docs"]), float(row["pct_remaining_chars"]))
        for row in edition_rows
    ]
    labels = kmeans(points, k=k, iters=iters, seed=seed)
    cluster_score: dict[int, float] = {}
    for lab, row in zip(labels, edition_rows):
        score = (float(row["pct_remaining_docs"]) + float(row["pct_remaining_chars"])) / 2.0
        cluster_score.setdefault(lab, 0.0)
        cluster_score[lab] += score
    counts: dict[int, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    ranked = sorted(
        cluster_score,
        key=lambda lab: cluster_score[lab] / max(1, counts[lab]),
        reverse=True,
    )
    lab_to_tier = {lab: idx + 1 for idx, lab in enumerate(ranked)}
    # If fewer than 4 clusters, remaining unused tier numbers stay unused.
    return {row["lang"]: lab_to_tier[lab] for row, lab in zip(edition_rows, labels)}
