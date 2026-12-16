
from __future__ import annotations
import re
_SENT=re.compile(r"(?<=[.!?])\s+")

def chunk_document(text: str, max_chars: int)->list[str]:
    sents=[s.strip() for s in _SENT.split(text.strip()) if s.strip()]
    if not sents: return [text.strip()] if text.strip() else []
    chunks=[]; cur=""
    for s in sents:
        if not cur: cur=s
        elif len(cur)+1+len(s) <= max_chars: cur=cur+" "+s
        else:
            chunks.append(cur); cur=s
    if cur: chunks.append(cur)
    return chunks

def rouge1_f1(a: str, b: str)->float:
    ta=a.lower().split(); tb=b.lower().split()
    if not ta or not tb: return 0.0
    from collections import Counter
    ca,cb=Counter(ta),Counter(tb)
    overlap=sum(min(ca[w],cb[w]) for w in ca)
    p=overlap/len(tb); r=overlap/len(ta)
    if p+r==0: return 0.0
    return 2*p*r/(p+r)
