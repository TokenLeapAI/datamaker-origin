
from __future__ import annotations
import math, re
from collections import Counter
_TOKEN=re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())

def jaccard(a: str, b: str) -> float:
    sa,sb=set(tokenize(a)),set(tokenize(b))
    if not sa or not sb: return 0.0
    return len(sa & sb)/len(sa | sb)

class TfidfIndex:
    def __init__(self, docs: list[str]):
        self.toks=[tokenize(d) for d in docs]
        df=Counter()
        for t in self.toks:
            for w in set(t): df[w]+=1
        n=max(len(docs),1)
        self.idf={w: math.log((n+1)/(df[w]+1))+1.0 for w in df}
        self.vocab=sorted(self.idf)
        self.vecs=[self.vectorize_tokens(t) for t in self.toks]

    def vectorize_tokens(self, toks: list[str]) -> list[float]:
        if not toks: return [0.0]*len(self.vocab)
        tf=Counter(toks); total=float(len(toks))
        vec=[(tf[w]/total)*self.idf.get(w,0.0) for w in self.vocab]
        n=math.sqrt(sum(v*v for v in vec)) or 1.0
        return [v/n for v in vec]

    def cosine(self, i: int, j: int) -> float:
        a,b=self.vecs[i], self.vecs[j]
        return sum(x*y for x,y in zip(a,b))

def nearest_pairs(docs: list[dict], threshold: float, max_pairs: int) -> list[tuple[int,int,float]]:
    index=TfidfIndex([d["text"] for d in docs])
    pairs=[]
    n=len(docs)
    for i in range(n):
        best_j, best = None, -1.0
        for j in range(n):
            if i==j: continue
            s=index.cosine(i,j)
            if s>best: best, best_j=s,j
        if best_j is not None and best >= threshold:
            a,b=sorted((i,best_j))
            pairs.append((a,b,best))
    # unique undirected pairs sorted by score
    uniq={}
    for a,b,s in pairs:
        uniq[(a,b)]=max(s, uniq.get((a,b), -1))
    out=[(a,b,s) for (a,b),s in uniq.items()]
    out.sort(key=lambda x: x[2], reverse=True)
    return out[:max_pairs]
