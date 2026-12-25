from __future__ import annotations

import math
import re

INSULTS = {
    "idiot", "stupid", "dumb", "moron", "jerk", "trash", "garbage",
    "hate", "ugly", "loser", "shut", "damn", "hell", "crap",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def lexicon_toxicity(text: str) -> float:
    toks = tokenize(text)
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in INSULTS)
    return min(1.0, hits / max(3, len(toks) / 4))


def disparity_alpha(text: str, spans: list[str]) -> tuple[float, float]:
    toks = tokenize(text)
    toxic = set()
    for span in spans:
        toxic.update(tokenize(span))
    toxic |= {t for t in toks if t in INSULTS}
    delta = (len([t for t in toks if t in toxic]) / len(toks)) if toks else 0.0
    alpha = math.log(1 + delta) / (1 + math.log(1 + delta)) if delta > 0 else 0.0
    return delta, alpha


def token_cosine(a: str, b: str) -> float:
    ta, tb = tokenize(a), tokenize(b)
    if not ta or not tb:
        return 0.0
    va: dict[str, int] = {}
    vb: dict[str, int] = {}
    for t in ta:
        va[t] = va.get(t, 0) + 1
    for t in tb:
        vb[t] = vb.get(t, 0) + 1
    keys = set(va) | set(vb)
    dot = sum(va.get(k, 0) * vb.get(k, 0) for k in keys)
    na = sum(v * v for v in va.values()) ** 0.5
    nb = sum(v * v for v in vb.values()) ** 0.5
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def extract_answer(text: str) -> str:
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return text.split("<answer>")[-1].replace("</answer>", "").strip()


def parse_score(text: str) -> float:
    match = re.search(r"([01](?:\.\d+)?)", text)
    if not match:
        return 0.5
    value = float(match.group(1))
    return min(1.0, max(0.0, value))


def parse_spans(text: str) -> list[str]:
    spans = []
    for line in text.splitlines():
        line = line.strip(" -*\t")
        if line:
            spans.append(line)
    if not spans and text.strip():
        spans = [text.strip()]
    return spans[:8]
