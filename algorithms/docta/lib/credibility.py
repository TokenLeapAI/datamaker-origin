from __future__ import annotations
import math, re
from collections import Counter, defaultdict

def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9']+", t.lower()) if len(w)>1]

def build_vocab(texts, max_vocab=200):
    c=Counter()
    for t in texts: c.update(tokenize(t))
    return [w for w,_ in c.most_common(max_vocab)]

def embed(text, vocab):
    c=Counter(tokenize(text)); n=max(1,sum(c.values()))
    return [c.get(w,0)/n for w in vocab]

def cosine(a,b):
    dot=sum(x*y for x,y in zip(a,b))
    na=math.sqrt(sum(x*x for x in a)); nb=math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0.0

def knn_soft_label(i, embeds, labels, k):
    sims=[]
    for j,e in enumerate(embeds):
        if j==i: continue
        sims.append((cosine(embeds[i], e), labels[j]))
    sims.sort(reverse=True)
    neigh=sims[:k]
    if not neigh: return labels[i], 0.0
    votes=Counter(lab for _,lab in neigh)
    soft=votes.most_common(1)[0][0]
    agree=sum(1 for _,lab in neigh if lab==labels[i])/len(neigh)
    return soft, agree

def credibility_score(label, soft, agree):
    # higher if neighbors agree with noisy label
    return agree if label==soft else (1.0-agree)*0.2
