"""Rebalance A–E answer letters (from upstream rebalance_vqa.py)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from lib.parse import OPTION_KEYS, validate_mcq


def _compute_targets(n: int) -> dict[str, int]:
    base = n // 5
    rem = n % 5
    return {key: base + (1 if i < rem else 0) for i, key in enumerate(OPTION_KEYS)}


def _choose_target(cur_counts: dict[str, int], targets: dict[str, int]) -> str:
    best_label = OPTION_KEYS[0]
    best_gap = -10**9
    for key in OPTION_KEYS:
        gap = targets[key] - cur_counts.get(key, 0)
        if gap > best_gap:
            best_gap = gap
            best_label = key
    return best_label


def _build_mapping(old_correct: str, new_correct: str) -> dict[str, str]:
    mapping: dict[str, str] = {old_correct: new_correct}
    remaining_new = [key for key in OPTION_KEYS if key != new_correct]
    remaining_old = [key for key in OPTION_KEYS if key != old_correct]
    for old_key, new_key in zip(remaining_old, remaining_new):
        mapping[old_key] = new_key
    return mapping


def _remap_options(options: dict[str, str], mapping: dict[str, str]) -> dict[str, str]:
    inv = {new: old for old, new in mapping.items()}
    return {key: options[inv[key]] for key in OPTION_KEYS}


def rebalance_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_indices: list[int] = []
    initial_counts: Counter[str] = Counter()
    for idx, rec in enumerate(records):
        mcq, err = validate_mcq(rec.get("generated_vqa"))
        if err is None and mcq is not None:
            valid_indices.append(idx)
            initial_counts[mcq["answer"]] += 1

    n = len(valid_indices)
    targets = _compute_targets(n)
    cur_counts: dict[str, int] = {key: 0 for key in OPTION_KEYS}
    out: list[dict[str, Any]] = []

    valid_set = set(valid_indices)
    for idx, rec in enumerate(records):
        if idx not in valid_set:
            out.append(dict(rec))
            continue
        mcq, _ = validate_mcq(rec.get("generated_vqa"))
        assert mcq is not None
        old = mcq["answer"]
        new = _choose_target(cur_counts, targets)
        mapping = _build_mapping(old, new)
        remapped = {
            "question": mcq["question"],
            "options": _remap_options(mcq["options"], mapping),
            "answer": new,
        }
        cur_counts[new] = cur_counts.get(new, 0) + 1
        updated = dict(rec)
        updated["generated_vqa"] = remapped
        updated["question"] = remapped["question"]
        updated["options"] = remapped["options"]
        updated["answer"] = remapped["answer"]
        updated["answer_remap"] = {"from": old, "to": new, "mapping": mapping}
        out.append(updated)
    return out
