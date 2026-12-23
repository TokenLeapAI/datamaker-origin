#!/usr/bin/env python3
"""GOT-D-style OT-gradient warm-up data selection (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import bind_run_output_dir, load_config
from lib.embed import build_vocab, embed, mean_dist_to_targets
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl

logger = logging.getLogger(__name__)


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    c = logging.StreamHandler()
    c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true", help="No-op (no LLM stage)")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)

    logger.info("=== Stage 1: Load ===")
    targets = load_jsonl(config.target)
    candidates = load_jsonl(config.candidates)
    write_jsonl(run_dir / "loaded_target.jsonl", targets)
    write_jsonl(run_dir / "loaded_candidates.jsonl", candidates)
    logger.info("targets=%d candidates=%d", len(targets), len(candidates))

    logger.info("=== Stage 2: Embed (BoW stand-in) ===")
    texts = [r.get("text", "") for r in targets + candidates]
    vocab = build_vocab(texts)
    t_vecs = [embed(r.get("text", ""), vocab) for r in targets]
    c_vecs = [embed(r.get("text", ""), vocab) for r in candidates]
    write_json(run_dir / "embeddings.json", {"vocab_size": len(vocab), "n_target": len(t_vecs), "n_cand": len(c_vecs)})
    logger.info("vocab=%d", len(vocab))

    logger.info("=== Stage 3: OT gradient stand-in ===")
    scored = []
    for r, vec in zip(candidates, c_vecs):
        dist = mean_dist_to_targets(vec, t_vecs)
        score = -dist
        row = {**r, "mean_ot_cost": dist, "ot_grad_score": score}
        scored.append(row)
        append_jsonl(run_dir / "scores.jsonl", row)
        logger.info("%s cost=%.4f score=%.4f", r["id"], dist, score)

    logger.info("=== Stage 4: Select top-k ===")
    ranked = sorted(scored, key=lambda x: x["ot_grad_score"], reverse=True)
    k = max(1, min(config.select_k, len(ranked)))
    keep_ids = {r["id"] for r in ranked[:k]}
    kept = []
    for r in scored:
        if r["id"] in keep_ids:
            kept.append(r)
            append_jsonl(run_dir / "kept.jsonl", r)
            logger.info("KEEP %s", r["id"])
        else:
            append_jsonl(run_dir / "filtered.jsonl", r)
            logger.info("FILTER %s", r["id"])

    write_json(
        run_dir / "run_summary.json",
        {
            "targets": len(targets),
            "candidates": len(candidates),
            "kept": len(kept),
            "select_k": config.select_k,
            "artifacts": [
                "loaded_target.jsonl",
                "loaded_candidates.jsonl",
                "embeddings.json",
                "scores.jsonl",
                "kept.jsonl",
                "filtered.jsonl",
                "run.log",
            ],
        },
    )
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
