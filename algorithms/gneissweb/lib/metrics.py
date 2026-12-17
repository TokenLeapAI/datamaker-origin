from __future__ import annotations
import re
from typing import Dict, List, Tuple

_WORD=re.compile(r"[A-Za-z0-9']+")
_SENT=re.compile(r"[^.!?]+[.!?]|[^.!?]+$")

KEY_HINTS = {
    'science': ['photosynthesis','chlorophyll','enzyme','physics','chemistry','biology','hypothesis'],
    'education': ['students','learn','class','school','teacher','curriculum'],
    'technology': ['api','http','software','engineer','endpoint','token','computer'],
    'medical': ['hypertension','blood','clinical','patient','cardiovascular','diagnosis','medication'],
}

def tokenize_ws(text: str) -> List[str]:
    return [t for t in re.split(r'\s+', text.strip()) if t]

def mcalpine_eflaw(text: str) -> float:
    words = _WORD.findall(text)
    if not words:
        return 999.0
    mini = sum(1 for w in words if len(w) <= 3)
    sents = [s.strip() for s in _SENT.findall(text) if s.strip()]
    n_sent = max(len(sents), 1)
    return (len(words) + mini) / n_sent

def category_heuristic(text: str) -> Tuple[str, Dict[str,float]]:
    low = text.lower()
    scores = {}
    for cat, hints in KEY_HINTS.items():
        scores[cat] = sum(1.0 for h in hints if h in low)
    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return 'other', {**scores, 'other': 1.0}
    return best, scores

def quality_heuristic(text: str) -> Dict[str,float]:
    """Stand-in for fastText DCLM / Cosmo scores (0-1)."""
    low = text.lower()
    spam_marks = sum(low.count(x) for x in ['buy', 'click', '$$$$', '!!!', '@@@'])
    alpha = sum(c.isalpha() for c in text)
    ratio = alpha / max(len(text), 1)
    educational = any(h in low for hints in KEY_HINTS.values() for h in hints)
    dclm = 0.8 if educational and ratio > 0.6 and spam_marks < 3 else (0.0005 if spam_marks >= 3 or ratio < 0.3 else 0.05)
    cosmo = 0.5 if educational else (0.01 if spam_marks >= 3 else 0.02)
    if spam_marks >= 5:
        dclm, cosmo = 0.0001, 0.001
    return {'phi_dclm': float(dclm), 'phi_cosmo': float(cosmo)}

def tokens_per_char(text: str) -> float:
    toks = tokenize_ws(text)
    chars = len(text)
    if chars == 0: return 0.0
    return len(toks) / chars

def exact_substring_dupes(docs: List[dict], min_tokens: int) -> set:
    """Sharded exact-substring dedup stand-in: mark later docs sharing a long token window with an earlier doc."""
    seen = {}
    dup_ids = set()
    for d in docs:
        toks = tokenize_ws(d.get('text',''))
        if len(toks) < min_tokens:
            continue
        # use first min_tokens window as fingerprint key (fixture-scale stand-in for suffix-array >50)
        key = ' '.join(toks[:min_tokens])
        if key in seen:
            dup_ids.add(d['id'])
        else:
            seen[key] = d['id']
    return dup_ids

def ensemble_keep(ann: dict, cfg) -> Tuple[bool, str]:
    cat = ann['category']
    key = cat in set(cfg.key_categories)
    r_th = cfg.readability_key_categories if key else cfg.readability_other
    t_lo = cfg.tpc_key_low if key else cfg.tpc_other_low
    t_hi = cfg.tpc_key_high if key else cfg.tpc_other_high
    quality_ok = (ann['phi_dclm'] > cfg.tau_dclm) or (ann['phi_cosmo'] > cfg.tau_cosmo)
    read_ok = ann['readability'] < r_th
    tpc_ok = t_lo < ann['tokens_per_char'] < t_hi
    # Rule 5: (quality AND readability) OR (quality AND tpc in band)
    keep = (quality_ok and read_ok) or (quality_ok and tpc_ok)
    reason = f"quality={quality_ok} read_ok={read_ok} tpc_ok={tpc_ok} cat={cat}"
    return keep, reason
