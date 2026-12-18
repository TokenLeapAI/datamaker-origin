from __future__ import annotations
import re
from typing import List

def syntax_ok(code: str) -> bool:
    try:
        compile(code, "<string>", "exec")
        return True
    except SyntaxError:
        return False

def comment_ratio(code: str) -> float:
    lines=[ln for ln in code.splitlines() if ln.strip()]
    if not lines: return 0.0
    comments=sum(1 for ln in lines if ln.strip().startswith('#'))
    return comments/len(lines)

def heuristic_style_score(code: str) -> float:
    """Stand-in when pylint is disabled/unavailable (0-10)."""
    score=10.0
    if not syntax_ok(code): return 0.0
    cr=comment_ratio(code)
    if cr>=1.0: return 0.0
    score *= (1-cr)
    # tiny/unnamed penalties
    if re.search(r"\bdef\s+[a-z]\(", code): score -= 1.0
    if "def " not in code: score -= 2.0
    return max(0.0, min(10.0, score))

def jaccard_tokens(a: str, b: str) -> float:
    ta=set(re.findall(r"[A-Za-z0-9_]+", a.lower()))
    tb=set(re.findall(r"[A-Za-z0-9_]+", b.lower()))
    if not ta or not tb: return 0.0
    return len(ta & tb)/len(ta | tb)

def is_contaminated(text: str, refs: List[dict], thr: float) -> bool:
    return any(jaccard_tokens(text, r.get('text','')) >= thr for r in refs)
