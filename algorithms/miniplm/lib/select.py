from __future__ import annotations

import re


def parse_teacher_score(raw: str) -> float | None:
    """Parse a 1–100 score from the teacher proxy response."""
    if not raw:
        return None
    text = raw.strip()
    # prefer explicit SCORE: N
    m = re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if not nums:
        return None
    val = float(nums[0])
    if 0 <= val <= 100:
        return val
    return None


def difference_select(
    rows: list[dict],
    *,
    sampling_ratio: float,
) -> tuple[list[dict], list[dict]]:
    """
    Keep top-alpha of non-ref pool by reward; drop reward < 0 as noise.
    Mirrors construct_pretrain_data.py sort-descending + ratio cut,
    plus paper noise filter log(p/p_ref) < 0.
    """
    pool = [r for r in rows if not r.get("in_d_ref")]
    # noise filter
    eligible = [r for r in pool if (r.get("reward") is not None and r["reward"] >= 0)]
    dropped_noise = [r for r in pool if r not in eligible]
    eligible_sorted = sorted(eligible, key=lambda r: r["reward"], reverse=True)
    k = max(1, int(len(eligible_sorted) * sampling_ratio)) if eligible_sorted else 0
    # if ratio*N rounds to 0 but we have eligible, keep at least 1
    if eligible_sorted and k == 0:
        k = 1
    kept = eligible_sorted[:k]
    kept_ids = {r["id"] for r in kept}
    filtered = [r for r in rows if r["id"] not in kept_ids]
    # annotate
    for r in kept:
        r["decision"] = "keep"
    for r in filtered:
        if r.get("in_d_ref"):
            r["decision"] = "d_ref_excluded"
        elif r in dropped_noise or (r.get("reward") is not None and r["reward"] < 0):
            r["decision"] = "noise_filter"
        else:
            r["decision"] = "below_topk"
    return kept, filtered
