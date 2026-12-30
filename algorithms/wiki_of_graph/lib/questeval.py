from __future__ import annotations

import re


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


def token_f1(pred: str, gold: str) -> float:
    pred_toks = tokens(pred)
    gold_toks = tokens(gold)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    gold_counts: dict[str, int] = {}
    for tok in gold_toks:
        gold_counts[tok] = gold_counts.get(tok, 0) + 1
    overlap = 0
    for tok in pred_toks:
        if gold_counts.get(tok, 0) > 0:
            overlap += 1
            gold_counts[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def mean(scores: list[float]) -> float:
    return sum(scores) / len(scores) if scores else 0.0
