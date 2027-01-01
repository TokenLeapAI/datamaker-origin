from __future__ import annotations

import re


def parse_score(raw: str, label: str) -> float:
    patterns = [
        rf"{label}\s*:\s*([0-9]+(?:\.[0-9]+)?)",
        r"Overall Cleanliness:\s*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw, re.I | re.M)
        if match:
            value = float(match.group(1))
            return max(0.0, min(5.0, value))
    return 2.5
