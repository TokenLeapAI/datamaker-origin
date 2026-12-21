from __future__ import annotations
import random, re
from collections import Counter, defaultdict
def toks(t): return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w)>2]
def vec(t, vocab):
    c=Counter(toks(t)); n=max(1,sum(c.values())); return [c.get(w,0)/n for w in vocab]
def build_vocab(docs, k=50):
    c=Counter(); 
    for d in docs: c.update(toks(d['text']))
    return [w for w,_ in c.most_common(k)]
def kmeans(docs, n_clusters, seed=0, iters=5):
    vocab=build_vocab(docs); X=[vec(d['text'],vocab) for d in docs]
    rng=random.Random(seed)
    cents=rng.sample(X, min(n_clusters,len(X)))
    while len(cents)<n_clusters: cents.append(cents[0][:])
    assign=[0]*len(X)
    for _ in range(iters):
        for i,x in enumerate(X):
            assign[i]=min(range(n_clusters), key=lambda j: sum((a-b)**2 for a,b in zip(x,cents[j])))
        for j in range(n_clusters):
            members=[X[i] for i,a in enumerate(assign) if a==j]
            if not members: continue
            d=len(members[0]); cents[j]=[sum(m[k] for m in members)/len(members) for k in range(d)]
    clusters=defaultdict(list)
    for i,a in enumerate(assign): clusters[a].append(i)
    return dict(clusters), vocab, X
def influence_proxy(doc_vec, ref_vecs):
    # cosine to mean reference as stand-in for attention-aware influence
    if not ref_vecs: return 0.0
    d=len(doc_vec)
    mean=[sum(r[k] for r in ref_vecs)/len(ref_vecs) for k in range(d)]
    dot=sum(a*b for a,b in zip(doc_vec,mean))
    na=sum(a*a for a in doc_vec)**0.5; nb=sum(b*b for b in mean)**0.5
    return dot/(na*nb) if na and nb else 0.0
