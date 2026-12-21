from __future__ import annotations
import re
from collections import Counter
def toks(t): return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w)>2]
def score(q,d):
    qt,dt=Counter(toks(q)),Counter(toks(d))
    return sum(qt[w]*dt[w] for w in qt)
def topk(query, docs, k):
    ranked=sorted(docs, key=lambda d: score(query,d.get('text','')), reverse=True)
    return ranked[:k]
