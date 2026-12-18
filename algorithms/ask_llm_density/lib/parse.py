from __future__ import annotations
import re

def parse_yes_prob(raw: str) -> float:
    text=(raw or '').strip().lower()
    # first token preference
    m=re.match(r"\s*(yes|no)\b", text)
    if m:
        return 1.0 if m.group(1)=='yes' else 0.0
    if 'yes' in text and 'no' not in text: return 1.0
    if 'no' in text and 'yes' not in text: return 0.0
    if 'yes' in text: return 0.7
    return 0.3
