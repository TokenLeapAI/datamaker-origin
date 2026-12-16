#!/usr/bin/env python3
"""Minimal Pile-like perplexity eval (WRAP stand-in; no pre-training)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.perplexity import (  # noqa: E402
    compute_perplexity,
    load_pile_val_jsonl,
    report_to_dict,
)
from lib.ppl_config import bind_run_output_dir, load_ppl_config  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"


def setup_logging(run_log: Path) -> Path:
    run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(run_log, mode="w", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return run_log


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score a Pile-like val JSONL with a local causal LM (default Pythia-160M)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data" / "config" / "ppl_quick.yaml",
        help="Path to perplexity eval YAML config",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = bind_run_output_dir(load_ppl_config(args.config.resolve()))
    except (OSError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    logger.info("Run dir: %s", config.output_dir)
    logger.info("Model: %s", config.model_name)
    logger.info("Val path: %s", config.pile_val)

    try:
        records = load_pile_val_jsonl(config.pile_val)
    except (OSError, ValueError) as exc:
        logger.error("Failed to load pile val: %s", exc)
        return 1

    domains = sorted({r["domain"] for r in records})
    logger.info("Loaded %d docs across %d domains", len(records), len(domains))

    try:
        report = compute_perplexity(
            records,
            model_name=config.model_name,
            max_length=config.max_length,
            stride=config.stride,
            device=config.device,
        )
    except Exception as exc:  # noqa: BLE001 — surface load/score failures cleanly
        logger.exception("Perplexity eval failed: %s", exc)
        return 1

    payload = report_to_dict(report)
    config.perplexity_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Overall PPL=%.4f over %d tokens (%d docs) on %s",
        report.perplexity,
        report.n_tokens,
        report.n_docs,
        report.device,
    )
    for domain in report.per_domain:
        logger.info(
            "  domain=%s docs=%d tokens=%d PPL=%.4f",
            domain.domain,
            domain.n_docs,
            domain.n_tokens,
            domain.perplexity,
        )
    logger.info("Wrote %s", config.perplexity_output)
    logger.info("Log: %s", config.run_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
