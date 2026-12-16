"""Rubric score annotation (from upstream anotate_rubric_score.py / compute_rubric.py)."""

from __future__ import annotations

from typing import Any

REQUIRED_TITLES = [
    "Stem Self-contained",
    "Vocabulary Constraint",
    "Diagnosis Leak",
    "Single Correct Option",
    "Option Type Consistency",
    "Clinical Validity",
    "Image–Text Consistency",
]


def extract_rubric(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    if isinstance(rec.get("rubric"), list):
        return rec["rubric"]
    rv = rec.get("rubric_verification")
    if isinstance(rv, dict) and isinstance(rv.get("rubric"), list):
        return rv["rubric"]
    return None


def compute_scores(items: list[dict[str, Any]]) -> tuple[int, int, int, int, float | None]:
    pos_w = 0
    pos_s = 0
    penalty = 0
    for item in items:
        cat = str(item.get("category", "")).strip().lower()
        try:
            weight = int(item.get("weight", 0))
        except (TypeError, ValueError):
            weight = 0
        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0

        if cat == "pitfall":
            if score < 0:
                penalty += -score
        else:
            if weight > 0:
                pos_w += weight
                if score < 0:
                    score = 0
                if score > weight:
                    score = weight
                pos_s += score
    final_score = pos_s - penalty
    norm = None if pos_w <= 0 else max(0.0, min(1.0, final_score / pos_w))
    return pos_w, pos_s, penalty, final_score, norm


def check_required(items: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    by_title: dict[str, dict[str, Any]] = {}
    for item in items:
        title = str(item.get("title", "")).strip()
        if title:
            by_title[title.lower()] = item

    missing: list[str] = []
    not_full: list[str] = []
    for req in REQUIRED_TITLES:
        item = by_title.get(req.lower())
        if item is None:
            missing.append(req)
            continue
        try:
            weight = int(item.get("weight", 0))
        except (TypeError, ValueError):
            weight = 0
        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        if not (weight > 0 and score == weight):
            not_full.append(req)

    reasons: list[str] = []
    if missing:
        reasons.append("missing_titles:" + ";".join(missing))
    if not_full:
        reasons.append("essential_not_full:" + ";".join(not_full))
    return (not missing and not not_full), reasons


def annotate_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    rv = out.get("rubric_verification")
    if isinstance(rv, dict) and "error" in rv:
        out["verify_pass"] = False
        out["verify_score"] = None
        out["verify_fail_reasons"] = [f"error:{rv.get('error')}"]
        return out

    rubric = extract_rubric(out)
    if not rubric:
        out["verify_pass"] = False
        out["verify_score"] = None
        out["verify_fail_reasons"] = ["missing_rubric"]
        return out

    _, _, _, _, norm = compute_scores(rubric)
    ok, reasons = check_required(rubric)
    out["verify_pass"] = bool(ok)
    out["verify_score"] = norm
    out["verify_fail_reasons"] = reasons
    return out
