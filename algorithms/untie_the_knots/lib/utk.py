from __future__ import annotations

import random
import string
from typing import Any

SPECIAL_PREFIXES = ("<H", "<T", "<S>", "</S>", "<s>", "<CL>", "</CL>")


def random_id(rng: random.Random, n: int = 6) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(rng.choice(alphabet) for _ in range(n))


def tokenize(text: str) -> list[str]:
    return [tok for tok in text.split() if tok]


def split_document(
    tokens: list[str],
    min_split_len: int,
    max_hops: int,
    rng: random.Random,
) -> list[list[str]]:
    if len(tokens) < min_split_len or max_hops < 2:
        return [tokens]
    hops = rng.randint(2, max_hops)
    hops = min(hops, len(tokens))
    if hops < 2:
        return [tokens]
    cuts = sorted(rng.sample(range(1, len(tokens)), hops - 1))
    bounds = [0] + cuts + [len(tokens)]
    return [tokens[start:end] for start, end in zip(bounds[:-1], bounds[1:])]


def knot_chunks(chunks: list[list[str]], rng: random.Random) -> list[dict[str, Any]]:
    hops = len(chunks)
    ids = [random_id(rng) for _ in chunks]
    knotted = []
    for idx, chunk in enumerate(chunks, start=1):
        tokens = ["<CL>", ids[idx - 1], "</CL>"]
        if idx > 1:
            tokens.append(f"<H{idx}>")
        tokens.extend(chunk)
        if idx < hops:
            tokens.append(f"<T{idx}>")
        knotted.append(
            {
                "chunk_index": idx,
                "chunk_id": ids[idx - 1],
                "tokens": tokens,
            }
        )
    if knotted:
        backtrace = ["<S>"]
        for i, chunk_id in enumerate(ids):
            if i:
                backtrace.append("<s>")
            backtrace.append(chunk_id)
        backtrace.append("</S>")
        knotted[-1]["tokens"] = knotted[-1]["tokens"] + backtrace
        knotted[-1]["backtrace"] = backtrace
    return knotted


def shuffle_parts(
    doc_parts: list[list[dict[str, Any]]],
    rng: random.Random,
    preserve_order: bool,
) -> list[dict[str, Any]]:
    indexed: list[tuple[int, int, dict[str, Any]]] = []
    for doc_idx, parts in enumerate(doc_parts):
        for part_idx, part in enumerate(parts):
            indexed.append((doc_idx, part_idx, part))
    if not indexed:
        return []
    last = indexed.pop()
    order = list(range(len(indexed)))
    rng.shuffle(order)
    shuffled = [indexed[i] for i in order]
    if preserve_order:
        positions: dict[int, list[int]] = {}
        for pos, (doc_idx, _, _) in enumerate(shuffled):
            positions.setdefault(doc_idx, []).append(pos)
        restored = list(shuffled)
        for doc_idx, pos_list in positions.items():
            parts = [shuffled[pos] for pos in pos_list]
            parts.sort(key=lambda item: item[1])
            for pos, item in zip(sorted(pos_list), parts):
                restored[pos] = item
        shuffled = restored
    shuffled.append(last)
    out = []
    for doc_idx, part_idx, part in shuffled:
        row = dict(part)
        row["doc_index"] = doc_idx
        row["part_index"] = part_idx
        out.append(row)
    return out


def apply_utk(
    docs: list[dict[str, Any]],
    min_split_len: int,
    max_hops: int,
    rng: random.Random,
    preserve_order: bool,
) -> dict[str, Any]:
    doc_parts = []
    chunk_meta = []
    for doc in docs:
        tokens = list(doc["tokens"])
        chunks = split_document(tokens, min_split_len, max_hops, rng)
        knotted = knot_chunks(chunks, rng)
        doc_parts.append(knotted)
        chunk_meta.append(
            {
                "doc_id": doc["doc_id"],
                "n_chunks": len(knotted),
                "chunk_ids": [item["chunk_id"] for item in knotted],
            }
        )
    shuffled = shuffle_parts(doc_parts, rng, preserve_order)
    tokens: list[str] = []
    for part in shuffled:
        tokens.extend(part["tokens"])
    return {
        "tokens": tokens,
        "text": " ".join(tokens),
        "chunks": chunk_meta,
        "parts": [
            {
                "doc_index": part["doc_index"],
                "chunk_index": part["chunk_index"],
                "chunk_id": part["chunk_id"],
                "tokens": part["tokens"],
            }
            for part in shuffled
        ],
    }


def loss_mask(tokens: list[str]) -> list[int]:
    mask = [1] * len(tokens)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in {"<S>", "<s>", "</S>", "<CL>", "</CL>"} or tok.startswith("<H") or tok.startswith("<T"):
            mask[i] = 0
        i += 1
    return mask
