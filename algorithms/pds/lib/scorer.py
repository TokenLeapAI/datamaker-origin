from __future__ import annotations
import math
import random
from collections import Counter

def tokenize(text: str):
    return [t for t in text.lower().split() if t]

def build_vocab(texts, max_vocab=200):
    c=Counter()
    for t in texts: c.update(tokenize(t))
    return [w for w,_ in c.most_common(max_vocab)]

def vectorize(text: str, vocab: list[str]):
    counts=Counter(tokenize(text))
    n=max(1,sum(counts.values()))
    return [counts.get(w,0)/n for w in vocab]

def fit_ridge(X, y, l2=1e-2):
    # normal equations (X^T X + l2 I) w = X^T y ; with bias in last dim
    n=len(X); d=len(X[0])+1
    # build XtX, Xty
    XtX=[[0.0]*d for _ in range(d)]
    Xty=[0.0]*d
    for row, yi in zip(X,y):
        xr=list(row)+[1.0]
        for i in range(d):
            Xty[i]+=xr[i]*yi
            for j in range(d):
                XtX[i][j]+=xr[i]*xr[j]
    for i in range(d-1):
        XtX[i][i]+=l2
    # gaussian elimination
    A=[XtX[i][:]+[Xty[i]] for i in range(d)]
    for col in range(d):
        pivot=max(range(col,d), key=lambda r: abs(A[r][col]))
        A[col],A[pivot]=A[pivot],A[col]
        piv=A[col][col] or 1e-12
        for j in range(col,d+1):
            A[col][j]/=piv
        for r in range(d):
            if r==col: continue
            factor=A[r][col]
            for j in range(col,d+1):
                A[r][j]-=factor*A[col][j]
    return [A[i][d] for i in range(d)]

def predict(w, x):
    return sum(wi*xi for wi,xi in zip(w, list(x)+[1.0]))

def gumbel_topk(scores: list[float], k: int, tau: float, seed: int):
    rng=random.Random(seed)
    noisy=[]
    for i,s in enumerate(scores):
        u=rng.random()
        g=-math.log(-math.log(max(u,1e-12)))
        noisy.append((s + tau*g, i))
    noisy.sort(reverse=True)
    return [i for _,i in noisy[:k]]
