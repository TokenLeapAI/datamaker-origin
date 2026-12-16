#!/usr/bin/env python3
"""Minimal Appendix C analysis (cosine / reading level / TTR; not training filters)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Avoid HF tokenizer thread hang on process exit
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.analysis import (  # noqa: E402
    load_real_docs,
    load_synthetic_jsonl,
    report_to_dict,
    run_analysis,
)
from lib.analysis_config import bind_run_output_dir, load_analysis_config  # noqa: E402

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
        description=(
            "Appendix C stand-in: real↔synthetic SimCSE cosine, "
            "Flesch–Kincaid reading level, and type–token ratio."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data" / "config" / "analysis_quick.yaml",
        help="Path to Appendix C analysis YAML config",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = bind_run_output_dir(load_analysis_config(args.config.resolve()))
    except (OSError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    logger.info("Run dir: %s", config.output_dir)
    logger.info("Embedding model: %s", config.embedding_model)
    logger.info("Real docs: %s", config.real_docs)
    logger.info("Synthetic: %s", config.synthetic)

    try:
        real_docs = load_real_docs(config.real_docs)
        synthetic = load_synthetic_jsonl(config.synthetic)
    except (OSError, ValueError) as exc:
        logger.error("Failed to load inputs: %s", exc)
        return 1

    logger.info("Loaded %d real / %d synthetic docs", len(real_docs), len(synthetic))

    try:
        report = run_analysis(
            real_docs,
            synthetic,
            embedding_model=config.embedding_model,
            device=config.device,
            remove_outliers=config.remove_outliers,
            outlier_z=config.outlier_z,
        )
    except Exception as exc:  # noqa: BLE001 — surface load/score failures cleanly
        logger.exception("Appendix C analysis failed: %s", exc)
        return 1

    payload = report_to_dict(report)
    config.analysis_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Pairs=%d mean cosine(real,synthetic)=%s mean cosine(real,real)=%s on %s",
        report.n_pairs,
        (
            f"{report.mean_cosine_real_synthetic:.4f}"
            if report.mean_cosine_real_synthetic is not None
            else "n/a"
        ),
        (
            f"{report.mean_cosine_real_real:.4f}"
            if report.mean_cosine_real_real is not None
            else "n/a"
        ),
        report.device,
    )
    for group in report.per_group:
        cos_str = (
            f"{group.mean_cosine_vs_real:.4f}"
            if group.mean_cosine_vs_real is not None
            else "n/a"
        )
        logger.info(
            "  group=%s docs=%d FK=%.2f TTR=%.3f cosine_vs_real=%s",
            group.group,
            group.n_docs,
            group.mean_flesch_kincaid,
            group.mean_ttr,
            cos_str,
        )
    logger.info("Wrote %s", config.analysis_output)
    logger.info("Log: %s", config.run_log)
    return 0


if __name__ == "__main__":
    # Hard-exit: transformers/tokenizers can leave non-daemon threads that block return
    os._exit(main())
