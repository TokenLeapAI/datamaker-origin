"""MinHash LSH deduplication on instruction requests (word-shingle stand-in)."""

from __future__ import annotations

import hashlib
import struct
from typing import Any


def _stable_hash(token: str) -> int:
    digest = hashlib.sha1(token.encode("utf-8")).digest()
    return struct.unpack(">I", digest[:4])[0]


def _tokenize_request(text: str) -> list[str]:
    """Whitespace word tokens — stand-in for Llama3 tokenizer input ids."""
    return [tok for tok in text.lower().split() if tok]


class _MinHash:
    def __init__(self, num_perm: int) -> None:
        self.num_perm = num_perm
        self.values = [0xFFFFFFFF] * num_perm

    def update(self, token: str) -> None:
        base = _stable_hash(token)
        for i in range(self.num_perm):
            # Simple independent hash family: h_i(x) = hash(x) xor mix(i)
            h = _stable_hash(f"{i}:{base}") ^ ((base * (i + 1) * 2654435761) & 0xFFFFFFFF)
            if h < self.values[i]:
                self.values[i] = h

    def jaccard(self, other: "_MinHash") -> float:
        if self.num_perm != other.num_perm:
            raise ValueError("num_perm mismatch")
        agree = sum(1 for a, b in zip(self.values, other.values) if a == b)
        return agree / float(self.num_perm)


def self_minhash_rm(
    data_pool: list[dict[str, Any]],
    *,
    threshold: float = 0.7,
    num_perm: int = 128,
    text_key: str = "request",
) -> tuple[list[dict[str, Any]], int]:
    """Remove near-duplicate docs by MinHash similarity on ``text_key``.

    Keeps the earliest index in each near-duplicate cluster (repo behavior).
    Returns (remaining_docs, deleted_count).
    """
    if not data_pool:
        return [], 0

    minhashes: list[_MinHash] = []
    for doc in data_pool:
        text = str(doc.get(text_key) or "")
        mh = _MinHash(num_perm)
        tokens = _tokenize_request(text)
        if not tokens:
            tokens = ["__empty__"]
        for tok in tokens:
            mh.update(tok)
        minhashes.append(mh)

    remove: set[int] = set()
    for i in range(len(data_pool)):
        if i in remove:
            continue
        for j in range(i + 1, len(data_pool)):
            if j in remove:
                continue
            if minhashes[i].jaccard(minhashes[j]) >= threshold:
                remove.add(j)

    remaining = [doc for idx, doc in enumerate(data_pool) if idx not in remove]
    return remaining, len(remove)
