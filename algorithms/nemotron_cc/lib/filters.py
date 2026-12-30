from __future__ import annotations

import hashlib
import re
from collections import Counter

TOKEN = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def exact_key(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def map_score_to_bucket(score: int) -> int:
    score = max(0, min(5, int(score)))
    return int(round(score * 19 / 5))


def table2_label(bucket: int) -> str:
    if bucket >= 19:
        return "High"
    if bucket == 18:
        return "Medium-High"
    if 12 <= bucket <= 17:
        return "Medium"
    if 7 <= bucket <= 11:
        return "Medium-Low"
    return "Low"


def chunk_segments(text: str, token_limit: int) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()] or [text.strip()]
    chunks: list[str] = []
    current: list[str] = []
    n_tokens = 0
    for line in lines:
        line_tokens = len(tokenize(line))
        if line_tokens > token_limit:
            continue
        if current and n_tokens + line_tokens > token_limit:
            chunks.append("\n".join(current))
            current = []
            n_tokens = 0
        current.append(line)
        n_tokens += line_tokens
    if current:
        chunks.append("\n".join(current))
    return chunks or [text.strip()]


def heuristic_drop_reason(text: str) -> str | None:
    tokens = tokenize(text)
    if len(tokens) < 20:
        return "too_short"
    mean_len = sum(len(tok) for tok in tokens) / len(tokens)
    if mean_len < 3 or mean_len > 10:
        return "mean_word_length"
    symbols = sum(ch in "#$%^*_+=<>|~" for ch in text)
    if symbols / max(len(tokens), 1) > 0.1:
        return "symbol_ratio"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        bullets = sum(ln.startswith(("-", "*", "•")) for ln in lines) / len(lines)
        ellipsis = sum(ln.endswith("...") or ln.endswith("…") for ln in lines) / len(lines)
        if bullets > 0.9:
            return "bullet_ratio"
        if ellipsis > 0.3:
            return "ellipsis_ratio"
    alpha = sum(any(ch.isalpha() for ch in tok) for tok in tokens) / len(tokens)
    if alpha < 0.6:
        return "alpha_ratio"
    counts = Counter(tokens)
    if counts.most_common(1)[0][1] / len(tokens) > 0.2:
        return "top_token_repeat"
    return None
