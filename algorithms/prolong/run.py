#!/usr/bin/env python3
"""ProLong: concatenate long sources, length-filter, pack, and mix ShortMix."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, write_json, write_jsonl
from lib.pack import (
    concat_groups,
    filter_min_length,
    pack_long,
    pack_short_to_long,
    pack_shortmix,
    sample_mix,
    tokenize,
)

logger = logging.getLogger(__name__)

SHORTMIX = (
    ("fineweb_edu", 0.27),
    ("fineweb", 0.27),
    ("wikipedia", 0.11),
    ("stackexchange", 0.11),
    ("tulu", 0.08),
    ("openwebmath", 0.08),
    ("arxiv", 0.08),
)
FINAL_MIX = (("code", 0.30), ("book", 0.30), ("textbook", 0.03), ("shortmix", 0.37))


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    config.run_log.write_text("", encoding="utf-8")
    file_handler = logging.FileHandler(config.run_log, "a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


def counts_from_ratios(size: int, ratios: tuple[tuple[str, float], ...]) -> dict[str, int]:
    raw = {name: size * ratio for name, ratio in ratios}
    counts = {name: int(value) for name, value in raw.items()}
    leftover = size - sum(counts.values())
    order = sorted(raw, key=lambda name: raw[name] - counts[name], reverse=True)
    for name in order:
        if leftover <= 0:
            break
        counts[name] += 1
        leftover -= 1
    return counts


def build_shortmix(rows: list[dict], pack_len: int, bucket: str, rng: random.Random) -> list[dict]:
    by_domain: dict[str, list[dict]] = {}
    for row in rows:
        by_domain.setdefault(row["domain"], []).append(row)
    ordered = []
    for domain, _ratio in SHORTMIX:
        items = list(by_domain.get(domain, []))
        rng.shuffle(items)
        ordered.extend(items)
    return pack_shortmix(ordered, pack_len, bucket)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    if args.print_llm_io:
        logger.info("print-llm-io is on; ProLong curation makes no LLM calls")

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded %d records", len(docs))

    logger.info("=== Stage 2: Concatenate repos and textbooks ===")
    code_files = [row for row in docs if row["kind"] == "code_file"]
    books = [
        {
            "id": row["id"],
            "kind": "book",
            "domain": "book",
            "text": row["text"],
            "tokens": len(tokenize(row["text"])),
            "source_ids": [row["id"]],
        }
        for row in docs
        if row["kind"] == "book"
    ]
    chapters = [row for row in docs if row["kind"] == "textbook_chapter"]
    repos = concat_groups(code_files, lambda row: row["repo"], "code", "repo")
    book_docs = concat_groups(chapters, lambda row: row["book"], "textbook", "textbook")
    subject_docs = concat_groups(
        [
            {
                "id": row["id"],
                "book": row["group"],
                "chapter": row["group"],
                "text": row["text"],
                "subject": next(ch["subject"] for ch in chapters if ch["book"] == row["group"]),
            }
            for row in book_docs
        ],
        lambda row: row["subject"],
        "textbook",
        "subject",
    )
    concatenated = repos + books + subject_docs
    write_jsonl(run_dir / "concatenated.jsonl", concatenated)
    logger.info("concatenated repos=%d books=%d textbooks=%d", len(repos), len(books), len(subject_docs))

    logger.info("=== Stage 3: Length filter ===")
    kept64, decisions64 = filter_min_length(concatenated, config.stage1_len)
    native512 = [row for row in kept64 if row["tokens"] >= config.stage2_len]
    only64 = [row for row in kept64 if row["tokens"] < config.stage2_len]
    decisions512 = [
        {"id": row["id"], "tokens": row["tokens"], "min_len": config.stage2_len, "keep": row["tokens"] >= config.stage2_len}
        for row in kept64
    ]
    write_jsonl(run_dir / "length_decisions.jsonl", decisions64 + decisions512)
    write_jsonl(run_dir / "long_kept.jsonl", kept64)
    logger.info("kept64=%d native512=%d only64=%d", len(kept64), len(native512), len(only64))

    logger.info("=== Stage 4: Pack ===")
    long_stage1 = pack_long(kept64, config.stage1_len, config.stage1_len, "64k")
    long_native512 = pack_long(native512, config.stage2_len, config.stage2_len, "512k")
    packed64_to_512 = []
    for domain in ("code", "book", "textbook"):
        domain_rows = [row for row in only64 if row["domain"] == domain]
        packed64_to_512.extend(
            row
            for row in pack_short_to_long(domain_rows, config.stage2_len, "64k-to-512k")
            if row["tokens"] >= config.stage2_len
        )
    short_docs = [row for row in docs if row["kind"] == "short"]
    short_stage1_all = build_shortmix(short_docs, config.stage1_len, "64k", rng)
    short_stage2_all = build_shortmix(short_docs, config.stage2_len, "512k", rng)
    short_stage1 = [row for row in short_stage1_all if row["tokens"] >= config.stage1_len]
    short_stage2 = [row for row in short_stage2_all if row["tokens"] >= config.stage2_len]
    write_jsonl(run_dir / "packed_long.jsonl", long_stage1 + long_native512 + packed64_to_512)
    write_jsonl(run_dir / "packed_short.jsonl", short_stage1_all + short_stage2_all)
    logger.info(
        "packed long64=%d native512=%d packed64to512=%d short64=%d short512=%d",
        len(long_stage1),
        len(long_native512),
        len(packed64_to_512),
        len(short_stage1),
        len(short_stage2),
    )

    logger.info("=== Stage 5: Stage mixes ===")
    mix_counts = counts_from_ratios(config.mix_size, FINAL_MIX)
    if mix_counts.get("textbook", 0) == 0 and any(row["domain"] == "textbook" for row in long_stage1):
        mix_counts["textbook"] = 1
        mix_counts["shortmix"] = max(0, mix_counts.get("shortmix", 0) - 1)

    def pools_stage1() -> dict[str, list[dict]]:
        return {
            "code": [row for row in long_stage1 if row["domain"] == "code"],
            "book": [row for row in long_stage1 if row["domain"] == "book"],
            "textbook": [row for row in long_stage1 if row["domain"] == "textbook"],
            "shortmix": short_stage1,
        }

    def domain_stage2(domain: str, n: int) -> list[dict]:
        native = [row for row in long_native512 if row["domain"] == domain]
        packed = [row for row in packed64_to_512 if row["domain"] == domain]
        if domain == "textbook" or not packed:
            return native or packed
        if domain == "code":
            n_native = max(1, n // 2) if native else 0
        else:
            n_native = max(1, round(n * 0.17)) if native else 0
        n_packed = max(0, n - n_native)
        chosen = []
        if native and n_native:
            chosen.extend(sample_mix({domain: native}, {domain: n_native}, rng, "stage2"))
        if packed and n_packed:
            chosen.extend(sample_mix({domain: packed}, {domain: n_packed}, rng, "stage2"))
        return chosen or native or packed

    stage1 = sample_mix(pools_stage1(), mix_counts, rng, "stage1")
    stage2_pools = {
        "code": domain_stage2("code", mix_counts.get("code", 0)),
        "book": domain_stage2("book", mix_counts.get("book", 0)),
        "textbook": domain_stage2("textbook", mix_counts.get("textbook", 0)),
        "shortmix": short_stage2,
    }
    stage2 = sample_mix(stage2_pools, mix_counts, rng, "stage2")
    write_jsonl(run_dir / "stage1.jsonl", stage1)
    write_jsonl(run_dir / "stage2.jsonl", stage2)
    write_jsonl(run_dir / "final.jsonl", stage2)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "concatenated": len(concatenated),
            "kept64": len(kept64),
            "stage1": len(stage1),
            "stage2": len(stage2),
            "final": len(stage2),
            "mix_counts": mix_counts,
            "stage1_len": config.stage1_len,
            "stage2_len": config.stage2_len,
            "artifacts": [
                "loaded_docs.jsonl",
                "concatenated.jsonl",
                "length_decisions.jsonl",
                "long_kept.jsonl",
                "packed_long.jsonl",
                "packed_short.jsonl",
                "stage1.jsonl",
                "stage2.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(stage2), run_dir)


if __name__ == "__main__":
    main()
