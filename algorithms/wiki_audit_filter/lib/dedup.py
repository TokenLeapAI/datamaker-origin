"""Exact hash and MinHash near-dup filters (texieve Deduplicate)."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text or "")


def exact_hash(text: str) -> str:
    return hashlib.md5("".join(tokenize(text)).encode("utf-8")).hexdigest()


def shingles(tokens: list[str], n: int) -> list[str]:
    if n <= 1:
        return tokens
    if len(tokens) < n:
        return [" ".join(tokens)] if tokens else []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _hash64(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def minhash_signature(items: Iterable[str], num_perm: int) -> list[int]:
    sig = [2**64 - 1] * num_perm
    values = list(items)
    if not values:
        return sig
    for perm in range(num_perm):
        sig[perm] = min(_hash64(item, perm) for item in values)
    return sig


def minhash_jaccard(a: list[int], b: list[int]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    hits = sum(1 for x, y in zip(a, b) if x == y)
    return hits / len(a)


def exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
