from __future__ import annotations

import re


def tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(tok) > 2}


def search_pages(query: str, pages: list[dict], k: int = 2) -> list[dict]:
    q = tokens(query)
    scored = []
    for page in pages:
        overlap = len(q & tokens(str(page.get("text") or "") + " " + str(page.get("entity") or "")))
        scored.append((overlap, page))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("id"))))
    return [page for score, page in scored[:k] if score > 0] or [page for _, page in scored[:k]]


def format_hits(hits: list[dict]) -> str:
    lines = []
    for i, page in enumerate(hits, 1):
        snippet = str(page.get("text") or "").replace("\n", " ")[:280]
        lines.append(f"[{i}] {page.get('entity')} | {page.get('url')} | {snippet}")
    return "\n".join(lines)


def _norm(text: str) -> str:
    text = (text or "").lower().replace("β", "beta").replace("α", "alpha")
    text = text.replace("adrenergic", " ").replace("%", " percent")
    return re.sub(r"\s+", " ", text).strip()


def answer_match(pred: str, gold: str) -> bool:
    p = _norm(pred)
    g = _norm(gold)
    if not p or not g:
        return False
    if g in p or p in g:
        return True
    pt, gt = tokens(p), tokens(g)
    if not pt or not gt:
        return False
    if gt <= pt or len(pt & gt) / len(gt) >= 0.6:
        return True
    return any(tok in p for tok in gt if len(tok) >= 4)
