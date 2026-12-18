from __future__ import annotations
import re

def parse_score(raw: str):
    if not raw: return None
    m=re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", raw)
    if m: return float(m.group(1))
    nums=re.findall(r"\d+(?:\.\d+)?", raw)
    if not nums: return None
    v=float(nums[0])
    return v if 0<=v<=100 else None
