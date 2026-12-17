#!/usr/bin/env python3
"""GneissWeb recipe quick-run: substring dedup + category/readability/TPC ensemble filter."""
from __future__ import annotations
import argparse, logging, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import GneissConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json
from lib.metrics import (
    category_heuristic, ensemble_keep, exact_substring_dupes, mcalpine_eflaw,
    quality_heuristic, tokens_per_char, tokenize_ws,
)

logger = logging.getLogger(__name__)

def setup_logging(config: GneissConfig):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true", help="No-op unless use_llm_quality=true")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    config = bind_run_output_dir(config, config.output_dir / f"run-{stamp}")
    setup_logging(config)

    docs = load_jsonl(config.documents)
    logger.info("loaded docs=%d", len(docs))
    dupes = exact_substring_dupes(docs, config.dedup_min_tokens)
    logger.info("dedup flagged=%s", sorted(dupes))

    kept = filtered = 0
    for d in docs:
        text = d.get("text", "")
        cat, cat_scores = category_heuristic(text)
        read = mcalpine_eflaw(text)
        tpc = tokens_per_char(text)
        q = quality_heuristic(text)
        ann = {
            "id": d["id"],
            "category": cat,
            "category_scores": cat_scores,
            "readability": read,
            "tokens_per_char": tpc,
            "n_tokens": len(tokenize_ws(text)),
            "phi_dclm": q["phi_dclm"],
            "phi_cosmo": q["phi_cosmo"],
            "dedup_hit": d["id"] in dupes,
        }
        if ann["dedup_hit"]:
            keep, reason = False, "exact_substring_dedup"
        else:
            keep, reason = ensemble_keep(ann, config)
        ann["keep"] = keep
        ann["reason"] = reason
        append_jsonl(config.annotations_output, ann)
        row = {"id": d["id"], "text": text, **ann}
        if keep:
            append_jsonl(config.kept_output, row); kept += 1
            logger.info("KEEP %s cat=%s read=%.1f tpc=%.3f dclm=%.4f", d["id"], cat, read, tpc, q["phi_dclm"])
        else:
            append_jsonl(config.filtered_output, row); filtered += 1
            logger.info("FILTER %s %s", d["id"], reason)

    summary = {"docs": len(docs), "kept": kept, "filtered": filtered, "dedup": len(dupes)}
    write_json(config.run_dir / "run_summary.json", summary)
    logger.info("done %s", summary)
    if kept == 0:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
