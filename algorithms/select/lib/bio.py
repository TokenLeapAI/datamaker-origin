"""BIO labeling, Viterbi decoding, and deletion-only reconstruction."""

from __future__ import annotations

import math
import re
from typing import Iterable

LABELS = ("B", "I", "O")
TOKEN_RE = re.compile(r"\S+")

# Stand-in transition scores for Appendix D when the trained SELECT head is absent.
# Encodes BIO constraints: I cannot start a document or follow O.
TRANSITIONS = {
    ("B", "B"): -1.2,
    ("B", "I"): 0.0,
    ("B", "O"): -0.4,
    ("I", "B"): -1.2,
    ("I", "I"): 0.0,
    ("I", "O"): -0.4,
    ("O", "B"): -0.2,
    ("O", "I"): -8.0,
    ("O", "O"): 0.0,
}


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def assign_bio(text: str, spans: Iterable[tuple[int, int]]) -> tuple[list[str], list[str]]:
    tokens = tokenize(text)
    kept = list(spans)
    labels: list[str] = []
    prev_in = False
    for _, start, end in tokens:
        inside = any(start < e and end > s for s, e in kept)
        if inside and not prev_in:
            labels.append("B")
        elif inside:
            labels.append("I")
        else:
            labels.append("O")
        prev_in = inside
    return [tok for tok, _, _ in tokens], labels


def emission_logprobs(labels: list[str], gold_mass: float = 0.96) -> list[dict[str, float]]:
    rest = (1.0 - gold_mass) / (len(LABELS) - 1)
    rows = []
    for gold in labels:
        row = {lab: math.log(gold_mass if lab == gold else rest) for lab in LABELS}
        rows.append(row)
    return rows


def viterbi(labels: list[str]) -> list[str]:
    if not labels:
        return []
    emit = emission_logprobs(labels)
    n = len(labels)
    score = [{lab: emit[0][lab] + (-8.0 if lab == "I" else 0.0) for lab in LABELS}]
    back: list[dict[str, str]] = [{}]
    for i in range(1, n):
        cur_score: dict[str, float] = {}
        cur_back: dict[str, str] = {}
        for lab in LABELS:
            best_prev = None
            best_val = -1e18
            for prev in LABELS:
                val = score[i - 1][prev] + TRANSITIONS[(prev, lab)]
                if val > best_val:
                    best_val = val
                    best_prev = prev
            cur_score[lab] = best_val + emit[i][lab]
            cur_back[lab] = best_prev or "O"
        score.append(cur_score)
        back.append(cur_back)
    last = max(LABELS, key=lambda lab: score[-1][lab])
    path = [last]
    for i in range(n - 1, 0, -1):
        last = back[i][last]
        path.append(last)
    path.reverse()
    return path


def reconstruct(text: str, tokens: list[str], labels: list[str]) -> str:
    spans = tokenize(text)
    kept_ranges = [(s, e) for (_, s, e), lab in zip(spans, labels) if lab in {"B", "I"}]
    if not kept_ranges:
        return ""
    # Keep original characters covering kept tokens, including internal whitespace
    # inside a contiguous kept run, but drop whitespace that only borders O tokens.
    pieces: list[str] = []
    run_start = kept_ranges[0][0]
    run_end = kept_ranges[0][1]
    for start, end in kept_ranges[1:]:
        gap = text[run_end:start]
        if gap.strip() == "":
            run_end = end
        else:
            pieces.append(text[run_start:run_end])
            run_start, run_end = start, end
    pieces.append(text[run_start:run_end])
    return "\n".join(p.strip() for p in pieces if p.strip())
