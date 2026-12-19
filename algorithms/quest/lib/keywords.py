from __future__ import annotations
import re
from collections import Counter, defaultdict

STOP={"the","a","an","and","or","of","to","in","on","for","with","is","are","was","were","be","by","at","from","as","that","this","it","its","into","about","what","how","why","when","where","who","which","can","do","does","did","will","would","should","could","i","you","we","they","he","she","them","their","our","my"}

def parse_queries(raw: str, n: int) -> list[str]:
    lines=[]
    for line in (raw or "").splitlines():
        line=line.strip().lstrip("0123456789.-) ").strip()
        if line: lines.append(line)
    if not lines and raw:
        lines=[raw.strip()]
    return lines[:n]

def extract_keywords(query: str, top_k: int = 3) -> list[str]:
    toks=[re.sub(r"[^a-z0-9-]","",t.lower()) for t in query.split()]
    toks=[t for t in toks if t and t not in STOP and len(t)>2]
    # score by length as weak RAKE stand-in + frequency
    c=Counter(toks)
    ranked=sorted(c.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
    return [w for w,_ in ranked[:top_k]]

def build_inverted(doc_keywords: dict[str, list[str]]):
    inv=defaultdict(set)
    for doc_id, kws in doc_keywords.items():
        for k in kws:
            inv[k].add(doc_id)
    return {k:sorted(v) for k,v in inv.items()}

def split_indexes(inv: dict[str, list[str]], long_min: int):
    long_idx={k:v for k,v in inv.items() if len(v)>=long_min}
    short_idx={k:v for k,v in inv.items() if len(v)<long_min}
    return short_idx, long_idx
