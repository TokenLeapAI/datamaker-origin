from __future__ import annotations

import hashlib
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
CODE_KEYWORDS = ("def ", "class ", "return ", "import ", "for ", "if ", "{", "};")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def shingles(text: str, n: int = 5) -> set[str]:
    toks = tokenize(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def minhash_key(text: str) -> str:
    grams = sorted(shingles(text, 5))[:32]
    return hashlib.md5("|".join(grams).encode("utf-8")).hexdigest()


def alphabetic_ratio(text: str) -> float:
    if not text:
        return 0.0
    letters = sum(ch.isalpha() for ch in text)
    return letters / max(len(text), 1)


def avg_line_length(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    return sum(len(ln) for ln in lines) / len(lines)


def is_garbled(text: str) -> bool:
    if not text.strip():
        return True
    if text.count("\ufffd") > 0:
        return True
    toks = tokenize(text)
    if len(toks) >= 8:
        counts = Counter(toks)
        most = counts.most_common(1)[0][1]
        if most / len(toks) > 0.45:
            return True
    return False


def heuristic_drop_reason(row: dict, min_tokens: int) -> str | None:
    text = row.get("text", "")
    toks = tokenize(text)
    if len(toks) < min_tokens:
        return "too_short"
    if is_garbled(text):
        return "garbled_or_repeated"
    if row.get("kind") == "code":
        if alphabetic_ratio(text) < 0.25:
            return "code_low_alpha"
        if avg_line_length(text) > 180:
            return "code_long_lines"
        if not any(k in text for k in CODE_KEYWORDS):
            return "code_no_keywords"
    return None


MATH_WORDS = ("equation", "theorem", "algebra", "integral", "matrix", "probability", "geometry", "solve")
CODE_WORDS = ("python", "function", "compiler", "algorithm", "runtime", "source code")
REASON_WORDS = ("therefore", "because", "hypothesis", "proof", "infer", "reason")


def topic_recall(row: dict) -> list[str]:
    text = row.get("text", "").lower()
    kind = row.get("kind", "")
    tags = []
    if kind in {"math", "query", "lean"} or any(w in text for w in MATH_WORDS):
        tags.append("math")
    if kind == "code" or any(w in text for w in CODE_WORDS):
        tags.append("code")
    if kind in {"science", "lean"} or any(w in text for w in REASON_WORDS):
        tags.append("reasoning")
    if kind == "web" and not tags:
        tags.append("web")
    return tags


def ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    toks = tokenize(text)
    if len(toks) < n:
        return [tuple(toks)] if toks else []
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def contamination_set(eval_rows: list[dict], n: int, max_count: int) -> set[tuple[str, ...]]:
    counts: Counter[tuple[str, ...]] = Counter()
    for row in eval_rows:
        counts.update(ngrams(row.get("text", ""), n))
    return {gram for gram, c in counts.items() if c <= max_count}


def overlap_ratio(text: str, contam: set[tuple[str, ...]], n: int) -> float:
    grams = ngrams(text, n)
    if not grams:
        return 0.0
    hit = sum(1 for g in grams if g in contam)
    return hit / len(grams)


def has_highlighted_answer(text: str) -> bool:
    lowered = text.lower()
    return ("\\boxed" in text) or ("boxed{" in lowered) or ("answer:" in lowered) or ("final answer" in lowered)


def parse_score(raw: str) -> int | None:
    match = re.search(r"score\s*[:=]\s*([1-5])", raw, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\b([1-5])\b", raw)
    return int(match.group(1)) if match else None
