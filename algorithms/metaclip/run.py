#!/usr/bin/env python3
"""MetaCLIP-style metadata substring match + independent sampling (quick run)."""
from __future__ import annotations
import argparse, logging, os, random, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl

logger = logging.getLogger(__name__)


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true", help="No-op")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)

    logger.info("=== Stage 1: Load ===")
    pairs = load_jsonl(config.pairs)
    meta_rows = load_jsonl(config.metadata)
    metadata = [m["entry"] for m in meta_rows]
    write_jsonl(run_dir / "loaded_pairs.jsonl", pairs)
    logger.info("pairs=%d metadata=%d t=%d", len(pairs), len(metadata), config.t)

    logger.info("=== Stage 2: Substring match ===")
    matches = []
    counts: Counter[str] = Counter()
    for p in pairs:
        text = (p.get("text") or "").lower()
        hit = [e for e in metadata if e.lower() in text]
        row = {**p, "matched_entries": hit}
        matches.append(row)
        append_jsonl(run_dir / "matches.jsonl", row)
        for e in hit:
            counts[e] += 1
        logger.info("%s matches=%s", p["id"], hit)

    write_json(run_dir / "counts.json", dict(counts))
    logger.info("=== Stage 3-4: Independent sampling ===")
    # Entry-level keep budget: for each entry, keep up to t matched pairs (random subsample if over)
    entry_to_pairs: dict[str, list[dict]] = defaultdict(list)
    for row in matches:
        for e in row["matched_entries"]:
            entry_to_pairs[e].append(row)

    selected_ids: set[str] = set()
    for entry, rows in entry_to_pairs.items():
        if len(rows) <= config.t:
            chosen = rows
            p = 1.0
        else:
            p = config.t / len(rows)
            chosen = [r for r in rows if rng.random() < p]
            # ensure at least min(t, len) if sampling emptied
            if not chosen:
                chosen = rng.sample(rows, config.t)
        for r in chosen:
            selected_ids.add(r["id"])
        logger.info("entry=%s count=%d p=%.3f selected_here=%d", entry, len(rows), p if len(rows) > config.t else 1.0, len(chosen))

    # Also drop pairs with no metadata match (quality filter)
    kept = []
    for row in matches:
        if not row["matched_entries"]:
            append_jsonl(run_dir / "filtered.jsonl", {**row, "decision": "no_match"})
            logger.info("FILTER %s no_match", row["id"])
        elif row["id"] in selected_ids:
            kept.append(row)
            append_jsonl(run_dir / "kept.jsonl", row)
            logger.info("KEEP %s", row["id"])
        else:
            append_jsonl(run_dir / "filtered.jsonl", {**row, "decision": "balanced_out"})
            logger.info("FILTER %s balanced_out", row["id"])

    write_json(run_dir / "run_summary.json", {"pairs": len(pairs), "kept": len(kept), "t": config.t, "artifacts": ["loaded_pairs.jsonl", "matches.jsonl", "counts.json", "kept.jsonl", "filtered.jsonl", "run.log"]})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
