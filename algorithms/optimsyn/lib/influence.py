
"""Influence stand-in: max TF-IDF cosine of QA text vs validation questions (no gradients)."""
from __future__ import annotations
import math, re
from collections import Counter
_TOKEN=re.compile(r"[a-z0-9]+")

def tokenize(t:str)->list[str]: return _TOKEN.findall(t.lower())

class Space:
    def __init__(self, docs: list[str]):
        toks=[tokenize(d) for d in docs]
        df=Counter(); 
        for t in toks:
            for w in set(t): df[w]+=1
        n=max(len(docs),1)
        self.idf={w: math.log((n+1)/(df[w]+1))+1 for w in df}
        self.vocab=sorted(self.idf)
    def vec(self, text: str)->list[float]:
        toks=tokenize(text)
        if not toks: return [0.0]*len(self.vocab)
        tf=Counter(toks); tot=float(len(toks))
        v=[(tf[w]/tot)*self.idf.get(w,0.0) for w in self.vocab]
        n=math.sqrt(sum(x*x for x in v)) or 1.0
        return [x/n for x in v]

def cosine(a,b):
    return sum(x*y for x,y in zip(a,b)) if a and b and len(a)==len(b) else 0.0

def influence_proxy(qa_text: str, validation: list[dict], space: Space)->float:
    qv=space.vec(qa_text)
    return max((cosine(qv, space.vec(v["question"]+" "+v["answer"])) for v in validation), default=0.0)
