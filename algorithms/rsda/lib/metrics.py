from __future__ import annotations

from typing import Iterable


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def minmax_norm(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def component_alignment(scores: dict, component: str) -> float:
    if component == "ins":
        return float(scores.get("ins_1", 0.0))
    if component == "inp":
        return max(float(scores.get("inp_1", 0.0)), float(scores.get("inp_2", 0.0)))
    return max(
        float(scores.get("out_0", 0.0)),
        float(scores.get("out_1", 0.0)),
        float(scores.get("out_2", 0.0)),
        float(scores.get("out_3", 0.0)),
    )


def strategy_mark(scores: dict, deltas: dict) -> dict:
    """Return mark indices. Output 0 = Explicit Reasoning (paper asymmetric index)."""
    ins_gap = 1.0 - float(scores.get("ins_1", 0.0))
    m_ins = 1 if ins_gap > deltas["ins"] else 0

    inp_gaps = {1: 1.0 - float(scores.get("inp_1", 0.0)), 2: 1.0 - float(scores.get("inp_2", 0.0))}
    best_inp = max(inp_gaps, key=inp_gaps.get)
    m_inp = best_inp if inp_gaps[best_inp] > deltas["inp"] else 0

    out_gaps = {j: 1.0 - float(scores.get(f"out_{j}", 0.0)) for j in (0, 1, 2, 3)}
    # Active strategies for gap max include 1-3; index 0 is the default rewrite.
    best_out = max((1, 2, 3), key=lambda j: out_gaps[j])
    m_out = best_out if out_gaps[best_out] > deltas["out"] else 0
    return {"ins": m_ins, "inp": m_inp, "out": m_out}
