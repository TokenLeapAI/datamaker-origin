from __future__ import annotations

import re


def tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(tok) > 2}


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def chunk_document(text: str, group: int = 2) -> list[str]:
    paras = [part.strip() for part in re.split(r"\n\s*\n", text or "") if part.strip()]
    if not paras:
        paras = [text.strip()]
    chunks = []
    for i in range(0, len(paras), group):
        chunks.append("\n\n".join(paras[i : i + group]))
    return chunks


def overlap_score(query: str, text: str) -> int:
    return len(tokens(query) & tokens(text))


def sentence_window(chunk: str, concept: str, window: int = 1, top_k: int = 3) -> list[str]:
    sents = split_sentences(chunk)
    if not sents:
        return [chunk]
    ranked = sorted(range(len(sents)), key=lambda i: (-overlap_score(concept, sents[i]), i))
    keep = set()
    for idx in ranked[:top_k]:
        if overlap_score(concept, sents[idx]) == 0 and keep:
            continue
        for j in range(max(0, idx - window), min(len(sents), idx + window + 1)):
            keep.add(j)
    if not keep:
        keep = set(range(min(len(sents), 2)))
    return [sents[i] for i in sorted(keep)]
