"""Light text decontamination stand-in (paper uses MinHash / FAISS / image hashes)."""

from __future__ import annotations

import re
from typing import Any


def normalize_stem(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^\w\s]", "", lowered)
    return lowered


def token_set(text: str) -> set[str]:
    return {tok for tok in normalize_stem(text).split() if tok}


def overlap_ratio(a: str, b: str) -> float:
    ta = token_set(a)
    tb = token_set(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return inter / max(len(ta), len(tb))


def is_contaminated(question: str, eval_stems: list[str], *, threshold: float) -> tuple[bool, str | None]:
    norm_q = normalize_stem(question)
    for stem in eval_stems:
        norm_s = normalize_stem(stem)
        if not norm_s:
            continue
        if norm_q == norm_s or norm_q in norm_s or norm_s in norm_q:
            return True, stem
        if overlap_ratio(question, stem) >= threshold:
            return True, stem
    return False, None


def decontaminate(
    records: list[dict[str, Any]],
    eval_stems: list[str],
    *,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for rec in records:
        question = ""
        gv = rec.get("generated_vqa")
        if isinstance(gv, dict) and isinstance(gv.get("question"), str):
            question = gv["question"]
        elif isinstance(rec.get("question"), str):
            question = rec["question"]
        dirty, matched = is_contaminated(question, eval_stems, threshold=threshold)
        if dirty:
            dropped.append({**rec, "_decontam_match": matched})
        else:
            kept.append(rec)
    return kept, dropped
