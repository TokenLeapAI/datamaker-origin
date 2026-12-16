"""Lightweight retrieve / dedup stand-ins (no local embedding model)."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

_TOKEN = re.compile(r"[a-z0-9]+", re.I)


def tokenize(text: str) -> set[str]:
    return {t.casefold() for t in _TOKEN.findall(text) if len(t) >= 3}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_score(doc_tokens: set[str], logic_tokens: set[str]) -> float:
    return jaccard(doc_tokens, logic_tokens)


def dedup_logics(
    logics: list[dict],
    *,
    threshold: float,
) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    rejected: list[dict] = []
    kept_tokens: list[set[str]] = []
    for logic in logics:
        blob = " ".join(
            [
                str(logic.get("summary", "")),
                " ".join(str(s) for s in logic.get("steps", [])),
            ]
        )
        tokens = tokenize(blob)
        dup_of = None
        for prev, prev_tokens in zip(kept, kept_tokens):
            if jaccard(tokens, prev_tokens) >= threshold:
                dup_of = prev["logic_id"]
                break
        if dup_of is not None:
            rejected.append(
                {
                    "logic_id": logic["logic_id"],
                    "stage": "logic_dedup",
                    "reason": "near_duplicate_logic",
                    "duplicate_of": dup_of,
                }
            )
            continue
        kept.append(logic)
        kept_tokens.append(tokens)
    return kept, rejected


def ngrams(text: str, n: int) -> set[str]:
    tokens = [t.casefold() for t in _TOKEN.findall(text)]
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def has_ngram_overlap(question: str, benchmarks: list[str], *, n: int) -> bool:
    q_grams = ngrams(question, n)
    if not q_grams:
        return False
    for bench in benchmarks:
        if q_grams & ngrams(bench, n):
            return True
    return False


def minhash_signature(text: str, *, num_perm: int = 32) -> list[int]:
    tokens = sorted(tokenize(text))
    if not tokens:
        return [0] * num_perm
    sig: list[int] = []
    for i in range(num_perm):
        best = None
        for tok in tokens:
            digest = hashlib.md5(f"{i}:{tok}".encode("utf-8")).hexdigest()
            val = int(digest[:8], 16)
            if best is None or val < best:
                best = val
        sig.append(best or 0)
    return sig


def minhash_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    equal = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return equal / len(sig_a)
