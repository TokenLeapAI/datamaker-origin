from __future__ import annotations
import math
from collections import Counter

def tokenize(t): return [x for x in t.lower().split() if x]

def fit_unigram(texts):
    c=Counter(); 
    for t in texts: c.update(tokenize(t))
    tot=sum(c.values()) or 1
    return {k:math.log(v/tot) for k,v in c.items()}, math.log(1.0/(tot+1))

def nll(text, priors, unk):
    toks=tokenize(text)
    if not toks: return 20.0
    return -sum(priors.get(t, unk) for t in toks)/len(toks)

def ppl(nll_val):
    return math.exp(min(nll_val, 20))

def select_band(scores, rate, criterion):
    # scores: list of (idx, ppl)
    ordered=sorted(scores, key=lambda x: x[1])
    n=len(ordered); k=max(1, int(n*rate))
    if criterion=='low':
        chosen=set(i for i,_ in ordered[:k])
    elif criterion=='high':
        chosen=set(i for i,_ in ordered[-k:])
    else:  # medium around median
        mid=n//2; half=k//2
        lo=max(0, mid-half); hi=min(n, lo+k)
        chosen=set(i for i,_ in ordered[lo:hi])
    return chosen
