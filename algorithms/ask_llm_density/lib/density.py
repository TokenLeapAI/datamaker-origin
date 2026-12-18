"""Bag-of-words embedding + RBF kernel density stand-in (no Sentence-T5 download)."""
from __future__ import annotations
import math, re
from collections import Counter
import random
from typing import List

_WORD=re.compile(r"[a-z0-9]+")

def tokenize(text: str):
    return _WORD.findall(text.lower())

def build_vocab(docs: List[str], max_vocab: int = 500):
    df=Counter()
    for t in docs:
        df.update(set(tokenize(t)))
    return [w for w,_ in df.most_common(max_vocab)]

def embed(text: str, vocab: List[str]):
    toks=tokenize(text)
    if not toks:
        return [0.0]*len(vocab)
    c=Counter(toks)
    vec=[float(c.get(w,0))/len(toks) for w in vocab]
    # l2 normalize
    n=math.sqrt(sum(x*x for x in vec)) or 1.0
    return [x/n for x in vec]

def rbf(a, b, bandwidth: float) -> float:
    dist2=sum((x-y)**2 for x,y in zip(a,b))
    return math.exp(-dist2/(2*bandwidth*bandwidth + 1e-12))

def density_scores(texts: List[str], bandwidth: float) -> List[float]:
    vocab=build_vocab(texts)
    embs=[embed(t, vocab) for t in texts]
    scores=[]
    for i,e in enumerate(embs):
        s=sum(rbf(e, embs[j], bandwidth) for j in range(len(embs)) if j!=i)
        scores.append(s)
    return scores

def ips_sample(ids: List[str], density: List[float], keep_ratio: float, rng: random.Random):
    # sample proportional to inverse density
    inv=[1.0/(d+1e-6) for d in density]
    total=sum(inv) or 1.0
    probs=[x/total for x in inv]
    k=max(1, int(round(len(ids)*keep_ratio)))
    # without replacement weighted
    chosen=[]; pool=list(range(len(ids))); p=list(probs)
    for _ in range(min(k,len(pool))):
        r=rng.random()*sum(p[i] for i in pool)
        acc=0.0; pick=pool[0]
        for i in pool:
            acc+=p[i]
            if acc>=r:
                pick=i; break
        chosen.append(ids[pick]); pool.remove(pick)
    return set(chosen)
