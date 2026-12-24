from __future__ import annotations
import re

EMAIL=re.compile(r'\b[\w.+-]+@[\w.-]+\.\w+\b')
PHONE=re.compile(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b')
HARM={'kill yourself','build a bomb'}

def mask_pii(text: str) -> str:
    text=EMAIL.sub('[EMAIL]', text)
    return PHONE.sub('[PHONE]', text)

def is_harmful(text: str) -> bool:
    low=text.lower()
    return any(x in low for x in HARM)

def tokens(text: str) -> list[str]:
    return re.findall(r'\S+', text)

def sentences(text: str) -> list[str]:
    parts=re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]

def ngrams(text: str, n=8) -> set[str]:
    toks=re.findall(r'[A-Za-z0-9]+', text.lower())
    if len(toks)<n: return {' '.join(toks)} if toks else set()
    return {' '.join(toks[i:i+n]) for i in range(len(toks)-n+1)}

def jaccard(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)
