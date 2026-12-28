from __future__ import annotations

import hashlib
import random
import re

KEEP_ALL = {"books", "arxiv", "wikipedia"}
CRAWLER = {"c4", "commoncrawl", "common crawl"}
DROP_SOURCES = {"stackexchange", "github"}


def token_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def english_heuristic(text: str) -> tuple[bool, float]:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False, 0.0
    ascii_letters = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    score = ascii_letters / len(letters)
    return score >= 0.9, score


def quality_heuristic(text: str) -> tuple[bool, str]:
    if not text.strip():
        return False, "empty"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        most = max(lines.count(ln) for ln in set(lines))
        if most >= 3 and most / len(lines) > 0.3:
            return False, "repeated_lines"
    chars = len(text)
    symbols = sum(1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in ".,;:'\"!?()-"))
    if chars and symbols / chars > 0.15:
        return False, "symbol_ratio"
    words = re.findall(r"[A-Za-z]+", text.lower())
    if words:
        uniq = len(set(words)) / len(words)
        if uniq < 0.2:
            return False, "low_lexical_diversity"
    return True, "ok"


def ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[A-Za-z0-9']+", (text or "").lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sample_sources(rows: list[dict], crawler_sample_rate: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    kept, decisions = [], []
    for row in rows:
        source = str(row.get("source") or "").strip().lower()
        if source in DROP_SOURCES:
            decisions.append({"doc_id": row.get("doc_id"), "stage": "source", "keep": False, "reason": f"drop_source:{source}"})
            continue
        if source in CRAWLER and rng.random() > crawler_sample_rate:
            decisions.append({"doc_id": row.get("doc_id"), "stage": "source", "keep": False, "reason": "crawler_sample"})
            continue
        if source not in KEEP_ALL and source not in CRAWLER:
            decisions.append({"doc_id": row.get("doc_id"), "stage": "source", "keep": False, "reason": f"unknown_source:{source}"})
            continue
        kept.append(row)
        decisions.append({"doc_id": row.get("doc_id"), "stage": "source", "keep": True, "reason": "kept"})
    return kept, decisions


CRAWL_LINE = re.compile(
    r"^(home\s*\|\s*about|copyright\b|all rights reserved|subscribe|sign up|share this|related articles)\b",
    re.IGNORECASE,
)


def strip_crawl_artifacts(text: str) -> str:
    kept = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if CRAWL_LINE.search(stripped):
            continue
        if stripped.count("|") >= 2 and len(stripped) < 80:
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
