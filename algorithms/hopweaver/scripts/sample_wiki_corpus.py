#!/usr/bin/env python3
"""Reservoir-sample N docs from HopWeaver wiki18 JSONL (HF or local)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

from tqdm import tqdm

DEFAULT_URL = (
    "https://huggingface.co/datasets/Shenzy2/HopWeaver_Data/resolve/main/"
    "wiki18_fulldoc_trimmed_4096.jsonl"
)


def _validate_record(raw: dict, *, line_no: int) -> dict:
    for key in ("id", "title", "contents"):
        if key not in raw:
            raise ValueError(f"Line {line_no}: missing '{key}'")
    doc_id = raw["id"]
    title = raw["title"]
    contents = raw["contents"]
    if not isinstance(doc_id, (str, int)) or str(doc_id).strip() == "":
        raise ValueError(f"Line {line_no}: invalid id")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Line {line_no}: invalid title")
    if not isinstance(contents, str) or not contents.strip():
        raise ValueError(f"Line {line_no}: invalid contents")
    out = {
        "id": str(doc_id).strip(),
        "title": title.strip(),
        "contents": contents.strip(),
    }
    if "doc_size" in raw:
        out["doc_size"] = raw["doc_size"]
    return out


def _open_source(source: str):
    path = Path(source)
    if path.exists():
        return path.open("r", encoding="utf-8"), path.stat().st_size
    req = urllib.request.Request(source, headers={"User-Agent": "hopweaver-sample/1.0"})
    handle = urllib.request.urlopen(req, timeout=120)
    size = handle.headers.get("Content-Length")
    return handle, int(size) if size else None


def reservoir_sample(
    *,
    source: str,
    sample_size: int,
    seed: int,
    min_doc_chars: int,
) -> list[dict]:
    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = 0
    handle, total_bytes = _open_source(source)
    try:
        # Binary-ish stream for remote; decode lines.
        if hasattr(handle, "read") and not hasattr(handle, "encoding"):
            import io

            text_iter = io.TextIOWrapper(handle, encoding="utf-8")
        else:
            text_iter = handle

        pbar = tqdm(
            total=total_bytes,
            unit="B",
            unit_scale=True,
            desc="Scanning wiki JSONL",
            disable=False,
        )
        bytes_read = 0
        for line_no, line in enumerate(text_iter, start=1):
            raw_line = line if isinstance(line, str) else line.decode("utf-8")
            encoded_len = len(raw_line.encode("utf-8")) + (
                0 if raw_line.endswith("\n") else 1
            )
            bytes_read += encoded_len
            pbar.update(encoded_len)
            stripped = raw_line.strip("\r").strip()
            if not stripped:
                continue
            record = _validate_record(json.loads(stripped), line_no=line_no)
            if len(record["contents"]) < min_doc_chars:
                continue
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append(record)
            else:
                j = rng.randrange(seen)
                if j < sample_size:
                    reservoir[j] = record
            if seen % 100000 == 0:
                pbar.set_postfix(kept=len(reservoir), eligible=seen)
        pbar.close()
    finally:
        handle.close()

    if len(reservoir) < sample_size:
        raise RuntimeError(
            f"Only found {len(reservoir)} eligible docs (need {sample_size}); "
            f"scanned {seen} eligible after min_doc_chars={min_doc_chars}"
        )
    return reservoir


def first_n_sample(
    *,
    source: str,
    sample_size: int,
    min_doc_chars: int,
) -> list[dict]:
    handle, total_bytes = _open_source(source)
    out: list[dict] = []
    try:
        if hasattr(handle, "read") and not hasattr(handle, "encoding"):
            import io

            text_iter = io.TextIOWrapper(handle, encoding="utf-8")
        else:
            text_iter = handle
        pbar = tqdm(
            total=sample_size,
            desc="Taking first-N docs",
        )
        for line_no, line in enumerate(text_iter, start=1):
            raw_line = line if isinstance(line, str) else line.decode("utf-8")
            stripped = raw_line.strip("\r").strip()
            if not stripped:
                continue
            record = _validate_record(json.loads(stripped), line_no=line_no)
            if len(record["contents"]) < min_doc_chars:
                continue
            out.append(record)
            pbar.update(1)
            if len(out) >= sample_size:
                break
        pbar.close()
    finally:
        handle.close()
    if len(out) < sample_size:
        raise RuntimeError(f"Only found {len(out)} eligible docs (need {sample_size})")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=DEFAULT_URL,
        help="Local JSONL path or HF resolve URL",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-doc-chars", type=int, default=200)
    parser.add_argument(
        "--method",
        choices=("reservoir", "first"),
        default="reservoir",
        help="reservoir = uniform over stream; first = first N eligible (faster)",
    )
    args = parser.parse_args()

    if args.sample_size < 1:
        print("--sample-size must be >= 1", file=sys.stderr)
        return 1

    print(
        f"Sampling {args.sample_size} docs via {args.method} "
        f"(seed={args.seed}, min_doc_chars={args.min_doc_chars})"
    )
    print(f"Source: {args.source}")
    if args.method == "reservoir":
        records = reservoir_sample(
            source=args.source,
            sample_size=args.sample_size,
            seed=args.seed,
            min_doc_chars=args.min_doc_chars,
        )
    else:
        records = first_n_sample(
            source=args.source,
            sample_size=args.sample_size,
            min_doc_chars=args.min_doc_chars,
        )

    # Stable order by numeric id when possible.
    def sort_key(doc: dict):
        try:
            return (0, int(doc["id"]))
        except ValueError:
            return (1, doc["id"])

    records.sort(key=sort_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} docs -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
