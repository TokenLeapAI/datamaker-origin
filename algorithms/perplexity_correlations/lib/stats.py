from __future__ import annotations
import math

def ranks(xs):
    # average ranks for ties
    n=len(xs); order=sorted(range(n), key=lambda i: xs[i])
    r=[0.0]*n; i=0
    while i<n:
        j=i
        while j+1<n and xs[order[j+1]]==xs[order[i]]: j+=1
        avg=(i+j)/2.0 + 1.0
        for k in range(i,j+1): r[order[k]]=avg
        i=j+1
    return r

def spearman(x,y):
    rx,ry=ranks(x),ranks(y)
    n=len(x)
    mx=sum(rx)/n; my=sum(ry)/n
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry))
    denx=math.sqrt(sum((a-mx)**2 for a in rx)); deny=math.sqrt(sum((b-my)**2 for b in ry))
    if denx==0 or deny==0: return 0.0
    return num/(denx*deny)

def project_simplex_capped(scores, caps, eps=1e-12):
    """Greedy linear stand-in: keep positive correlations, normalize with caps."""
    n=len(scores)
    w=[max(0.0, float(s)) for s in scores]
    # if all zero, uniform over caps
    if sum(w)<=eps:
        w=[1.0]*n
    # normalize then clip by caps iteratively
    for _ in range(20):
        s=sum(w) or 1.0
        w=[wi/s for wi in w]
        clipped=False
        for i in range(n):
            if w[i]>caps[i]+eps:
                w[i]=caps[i]; clipped=True
        if not clipped: break
        # redistribute remaining mass to uncapped
        rem=1.0-sum(w)
        free=[i for i in range(n) if w[i]<caps[i]-eps]
        if rem<=eps or not free: break
        # proportional to original positive scores among free
        base=[max(scores[i],0.0) for i in free]
        if sum(base)<=eps: base=[1.0]*len(free)
        sb=sum(base)
        for i,b in zip(free, base):
            w[i]=min(caps[i], w[i]+rem*(b/sb))
    s=sum(w) or 1.0
    return [wi/s for wi in w]
