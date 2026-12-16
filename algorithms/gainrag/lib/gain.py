"""Contrastive gain stand-in for paper Eq. 5 / repo ``ContrastiveTool``."""

from __future__ import annotations

import math


def contrastive_ppl_proxy(
    *,
    f1_with: float,
    f1_without: float,
    alpha: float,
) -> float:
    """Approximate ``PPL_CD`` without local causal-LM logits.

    Lower is better (more gain), matching repo sort order on ``PPL_CD``.

    Stand-in formula:

    ``exp(max(0, 1 - F1_c) + alpha * max(0, F1_empty - F1_c))``

    High retrieval-augmented F1 that beats the no-context baseline yields a
    lower score, mirroring context contribution after contrastive decoding.
    """
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    f1_with = _clamp01(f1_with)
    f1_without = _clamp01(f1_without)
    difficulty = max(0.0, 1.0 - f1_with)
    contrast = max(0.0, f1_without - f1_with)
    return math.exp(difficulty + alpha * contrast)


def transform_gain_label(ppl_cd: float) -> float:
    """Paper / repo label transform: ``v = -log(PPL_CD + 1)``."""
    if ppl_cd < 0:
        raise ValueError("PPL_CD must be non-negative")
    return -math.log(ppl_cd + 1.0)


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)
