#!/usr/bin/env python3
"""ENT-inspired offline noisy-example filtering (quick run)."""
from __future__ import annotations
import argparse, logging, re, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]  # repo root (algorithms/<name>/..)
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))
from common_lib.llm import chat, make_client
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json

logger = logging.getLogger(__name__)


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)


def parse_err(raw):
    m = re.search(r"(?i)error\s*[:=]\s*(\d+(?:\.\d+)?)", raw or "")
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    docs = load_jsonl(config.documents)
    prompt = load_text_prompt(config.project_root, "noise")
    scored = []
    for d in docs:
        raw = chat(
            client,
            prompt=fill(prompt, context=d["context"], target=d["target"]),
            name=f"err_{d['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        err = parse_err(raw)
        if err is None:
            err = 0.5
        row = {**d, "error_norm": err}
        scored.append(row)
        append_jsonl(run_dir / "scores.jsonl", row)
        logger.info("%s err=%.2f", d["id"], err)
    scored_sorted = sorted(scored, key=lambda r: r["error_norm"], reverse=True)
    n_drop = max(1, int(len(scored_sorted) * config.drop_ratio))
    drop_ids = {r["id"] for r in scored_sorted[:n_drop]}
    kept = []
    for r in scored:
        if r["id"] in drop_ids:
            append_jsonl(run_dir / "filtered.jsonl", {**r, "decision": "truncate"})
            logger.info("DROP %s", r["id"])
        else:
            kept.append(r)
            append_jsonl(run_dir / "kept.jsonl", r)
            logger.info("KEEP %s", r["id"])
    write_json(run_dir / "run_summary.json", {"docs": len(docs), "kept": len(kept), "dropped": len(drop_ids)})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
