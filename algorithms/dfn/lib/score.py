from __future__ import annotations
import math, re
from collections import Counter
def toks(t): return [w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w)>1]
def cos(a,b):
    ca,cb=Counter(toks(a)),Counter(toks(b)); keys=set(ca)|set(cb)
    if not keys: return 0.0
    dot=sum(ca[k]*cb[k] for k in keys)
    na=math.sqrt(sum(v*v for v in ca.values())); nb=math.sqrt(sum(v*v for v in cb.values()))
    return dot/(na*nb) if na and nb else 0.0
