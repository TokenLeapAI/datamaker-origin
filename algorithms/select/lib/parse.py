from __future__ import annotations

import re

DOC_RE = re.compile(r"\[doc\](.*?)\[/doc\]", re.DOTALL | re.IGNORECASE)


def parse_refinement(raw: str) -> tuple[str, str]:
    text = raw or ""
    reason = ""
    refined = ""
    lower = text.lower()
    reason_idx = lower.find("refinement_reason")
    refined_idx = lower.find("refined_text")
    blocks = [(m.start(), m.group(1)) for m in DOC_RE.finditer(text)]
    if refined_idx >= 0:
        after = [body for start, body in blocks if start >= refined_idx]
        if after:
            refined = after[0]
        if reason_idx >= 0:
            mid = [body for start, body in blocks if reason_idx <= start < refined_idx]
            if mid:
                reason = mid[0]
    elif blocks:
        refined = blocks[-1]
        if len(blocks) >= 2:
            reason = blocks[0]
    else:
        refined = text
    return reason.strip(), refined.strip()
