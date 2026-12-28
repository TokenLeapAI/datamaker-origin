#!/usr/bin/env python3
"""Diversity Diet: normalize French sentences and sample by Algorithm 1."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, write_json, write_jsonl
from lib.normalize import normalize_sentence, tokens
from lib.sample import gradient_sample, lee_sample, patient_add_only, shannon_entropy

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    if args.print_llm_io:
        logger.info("print-llm-io enabled; this pipeline makes no LLM calls")

    logger.info("=== Stage 1: Load and shuffle ===")
    rows = load_jsonl(config.sentences)
    rng.shuffle(rows)
    write_jsonl(run_dir / "loaded_sentences.jsonl", rows)
    logger.info("sentences=%d", len(rows))

    logger.info("=== Stage 2: Normalize ===")
    normalized = []
    for row in rows:
        item = {**row, "normalized": normalize_sentence(row["text"])}
        normalized.append(item)
        logger.info("normalize %s -> %s", row["id"], item["normalized"])
    write_jsonl(run_dir / "normalized_sentences.jsonl", normalized)

    logger.info("=== Stage 3: Split BASE / EXTENSION ===")
    base = normalized[: config.base_size]
    extension = normalized[config.base_size :]
    write_json(run_dir / "split.json", {"base": [row["id"] for row in base], "extension": [row["id"] for row in extension]})
    logger.info("base=%d extension=%d", len(base), len(extension))

    logger.info("=== Stage 4: Patient add-only sampling ===")
    diverse, trace = patient_add_only(base, extension, config.exhaustivities, config.max_size, tokens)
    write_jsonl(run_dir / "sampling_trace.jsonl", trace)
    write_jsonl(run_dir / "diverse.jsonl", diverse)
    for step in trace:
        logger.info("added %s entropy=%.4f size=%d", step["added_id"], step["entropy"], step["size"])

    logger.info("=== Stage 5: Comparison samplers ===")
    lee_rows, lee_trace = lee_sample(normalized, config.lee_epsilon, config.lee_traversals, tokens, rng)
    write_jsonl(run_dir / "lee_trace.jsonl", lee_trace)
    write_jsonl(run_dir / "lee_sample.jsonl", lee_rows)
    logger.info("lee size=%d entropy=%.4f", len(lee_rows), shannon_entropy([row["normalized"] for row in lee_rows], tokens))
    gd_rows, gd_trace = gradient_sample(normalized, config.gd_steps, config.gd_alpha, config.gd_lr, tokens, rng)
    write_jsonl(run_dir / "gd_trace.jsonl", gd_trace)
    write_jsonl(run_dir / "gd_sample.jsonl", gd_rows)
    logger.info("gd size=%d entropy=%.4f", len(gd_rows), shannon_entropy([row["normalized"] for row in gd_rows], tokens))

    logger.info("=== Stage 6: Random control and entropy ===")
    extra = config.max_size - len(base)
    random_extra = rng.sample(extension, k=min(extra, len(extension)))
    random_set = base + random_extra
    write_jsonl(run_dir / "random_control.jsonl", random_set)
    diverse_entropy = shannon_entropy([row["normalized"] for row in diverse], tokens)
    random_entropy = shannon_entropy([row["normalized"] for row in random_set], tokens)
    base_entropy = shannon_entropy([row["normalized"] for row in base], tokens)
    write_json(
        run_dir / "entropy.json",
        {
            "base": base_entropy,
            "diverse": diverse_entropy,
            "random": random_entropy,
            "lee": shannon_entropy([row["normalized"] for row in lee_rows], tokens),
            "gradient": shannon_entropy([row["normalized"] for row in gd_rows], tokens),
        },
    )
    logger.info("entropy base=%.4f diverse=%.4f random=%.4f", base_entropy, diverse_entropy, random_entropy)

    final_rows = [
        {
            "id": row["id"],
            "text": row["text"],
            "normalized": row["normalized"],
            "split": "base" if row["id"] in {item["id"] for item in base} else "extension",
            "entropy": diverse_entropy,
        }
        for row in diverse
    ]
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "sentences": len(rows),
            "diverse": len(diverse),
            "random": len(random_set),
            "entropy_diverse": diverse_entropy,
            "entropy_random": random_entropy,
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
