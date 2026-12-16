"""Ground-truth answer matching for Finish retention."""

from __future__ import annotations


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def answers_match(predicted: list[str], ground_truth: list[str]) -> bool:
    """Keep trajectory iff normalized predicted set equals the ground-truth set."""
    pred = {normalize_answer(a) for a in predicted if str(a).strip()}
    truth = {normalize_answer(a) for a in ground_truth if str(a).strip()}
    if not pred or not truth:
        return False
    return pred == truth
