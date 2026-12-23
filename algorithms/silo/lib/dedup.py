from __future__ import annotations
def ngrams(text, n):
    toks=text.lower().split()
    return set(tuple(toks[i:i+n]) for i in range(max(0,len(toks)-n+1)))
def jaccard(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)
