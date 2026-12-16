
from __future__ import annotations
import hashlib, re
_TOKEN=re.compile(r"[a-z0-9$\\]+", re.I)

def tokenize(text: str)->list[str]:
    return _TOKEN.findall(text.lower())

def shingles(tokens: list[str], n: int=5)->set[str]:
    if len(tokens)<n: return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)}

def minhash_sig(text: str, num_perm: int=32)->list[int]:
    sh=shingles(tokenize(text))
    if not sh: return [0]*num_perm
    sig=[]
    for i in range(num_perm):
        best=None
        for s in sh:
            h=int(hashlib.md5(f"{i}:{s}".encode()).hexdigest(),16)
            if best is None or h<best: best=h
        sig.append(best or 0)
    return sig

def minhash_jaccard(a: list[int], b: list[int])->float:
    if not a or not b or len(a)!=len(b): return 0.0
    return sum(x==y for x,y in zip(a,b))/len(a)

def tfidf_cosine(a: str, b: str)->float:
    ta,tb=tokenize(a),tokenize(b)
    if not ta or not tb: return 0.0
    ca,cb=Counter(ta),Counter(tb)
    vocab=sorted(set(ca)|set(cb))
    va=[ca.get(w,0) for w in vocab]; vb=[cb.get(w,0) for w in vocab]
    dot=sum(x*y for x,y in zip(va,vb))
    na=math.sqrt(sum(x*x for x in va)) or 1.0
    nb=math.sqrt(sum(x*x for x in vb)) or 1.0
    return dot/(na*nb)

from collections import Counter
import math
