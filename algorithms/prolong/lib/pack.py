from __future__ import annotations

from collections import defaultdict


def tokenize(text: str) -> list[str]:
    return text.split()


def detokenize(tokens: list[str]) -> str:
    return " ".join(tokens)


def concat_groups(rows: list[dict], key_fn, domain: str, kind: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    out = []
    for key, items in groups.items():
        items = sorted(items, key=lambda item: item.get("path") or item.get("chapter") or item["id"])
        text = "\n".join(item["text"] for item in items)
        out.append(
            {
                "id": f"{kind}:{key}",
                "kind": kind,
                "domain": domain,
                "group": key,
                "text": text,
                "tokens": len(tokenize(text)),
                "source_ids": [item["id"] for item in items],
            }
        )
    return out


def filter_min_length(rows: list[dict], min_len: int) -> tuple[list[dict], list[dict]]:
    kept, decisions = [], []
    for row in rows:
        n = row.get("tokens", len(tokenize(row["text"])))
        keep = n >= min_len
        decisions.append({"id": row["id"], "tokens": n, "min_len": min_len, "keep": keep})
        if keep:
            kept.append(row)
    return kept, decisions


def pack_long(rows: list[dict], pack_len: int, min_len: int, bucket: str) -> list[dict]:
    packed = []
    for row in rows:
        tokens = tokenize(row["text"])
        start = 0
        chunk_i = 0
        while start + min_len <= len(tokens):
            end = min(start + pack_len, len(tokens))
            if end - start < min_len:
                break
            piece = tokens[start:end]
            packed.append(
                {
                    "id": f"{row['id']}#{bucket}-{chunk_i}",
                    "domain": row["domain"],
                    "length_bucket": bucket,
                    "text": detokenize(piece),
                    "tokens": len(piece),
                    "indices": [[0, len(piece)]],
                    "source_ids": row.get("source_ids", [row["id"]]),
                }
            )
            start = end
            chunk_i += 1
    return packed


def pack_short_to_long(rows: list[dict], pack_len: int, bucket: str) -> list[dict]:
    packed = []
    buf: list[str] = []
    spans: list[list[int]] = []
    sources: list[str] = []
    seq_i = 0

    def flush() -> None:
        nonlocal buf, spans, sources, seq_i
        if not buf:
            return
        packed.append(
            {
                "id": f"pack64-{rows[0]['domain']}-{bucket}-{seq_i}",
                "domain": rows[0]["domain"] if rows else "long",
                "length_bucket": bucket,
                "text": detokenize(buf),
                "tokens": len(buf),
                "indices": spans,
                "source_ids": sources,
            }
        )
        seq_i += 1
        buf, spans, sources = [], [], []

    for row in rows:
        tokens = tokenize(row["text"])
        offset = 0
        while offset < len(tokens):
            room = pack_len - len(buf)
            take = tokens[offset : offset + room]
            start = len(buf)
            buf.extend(take)
            spans.append([start, len(buf)])
            if row["id"] not in sources:
                sources.append(row["id"])
            offset += len(take)
            if len(buf) >= pack_len:
                flush()
    if buf:
        flush()
    return packed


def pack_shortmix(rows: list[dict], pack_len: int, bucket: str) -> list[dict]:
    packed = []
    buf: list[str] = []
    spans: list[list[int]] = []
    sources: list[str] = []
    seq_i = 0

    def emit() -> None:
        nonlocal buf, spans, sources, seq_i
        packed.append(
            {
                "id": f"short-{bucket}-{seq_i}",
                "domain": "shortmix",
                "length_bucket": bucket,
                "text": detokenize(buf),
                "tokens": len(buf),
                "indices": spans,
                "source_ids": sources,
            }
        )
        seq_i += 1
        buf, spans, sources = [], [], []

    for row in rows:
        tokens = tokenize(row["text"])
        offset = 0
        while offset < len(tokens):
            room = pack_len - len(buf)
            take = tokens[offset : offset + room]
            start = len(buf)
            buf.extend(take)
            spans.append([start, len(buf)])
            sources.append(row["id"])
            offset += len(take)
            if len(buf) >= pack_len:
                emit()
    if buf:
        emit()
    return packed


def sample_mix(pools: dict[str, list[dict]], counts: dict[str, int], rng, stage: str) -> list[dict]:
    out = []
    for domain, n in counts.items():
        rows = pools.get(domain) or []
        if not rows or n <= 0:
            continue
        if len(rows) >= n:
            chosen = rng.sample(rows, n)
        else:
            chosen = [rng.choice(rows) for _ in range(n)]
        for i, row in enumerate(chosen):
            item = dict(row)
            item["stage"] = stage
            item["mix_id"] = f"{stage}-{domain}-{i}"
            out.append(item)
    return out
