#!/usr/bin/env python3
"""Easy Dataset preprocess: PDF → text / Markdown via pypdf or MinerU."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.io_utils import append_jsonl  # noqa: E402
from lib.parse_pdf_config import (  # noqa: E402
    ParsePdfConfig,
    bind_parse_output_dir,
    load_parse_pdf_config,
)
from lib.pdf_parse import convert_pdf, list_pdf_files  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 80


def setup_logging(config: ParsePdfConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(file_log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return file_log_path


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert PDF files to text/Markdown JSONL for Easy Dataset synthesis "
            "(backend=pypdf or mineru)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data" / "config" / "parse_pdf_quick.yaml",
        help="Path to parse YAML config",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_parse_output_dir(load_parse_pdf_config(args.config.resolve()))
    except (OSError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config)
    documents_path = config.output_files["documents"]
    markdown_dir = config.output_dir / "markdown"

    logger.info("Parse run dir: %s", config.output_dir)
    logger.info("PDF glob: %s", config.pdf_glob)
    logger.info("backend: %s", config.backend)
    if config.backend == "mineru":
        logger.info("mineru_tier: %s", config.mineru_tier)
    logger.info("extract_mode: %s", config.extract_mode)

    try:
        pdf_files = list_pdf_files(config.pdf_glob, config_dir=config.config_dir)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Found %d PDF file(s)", len(pdf_files))
    if config.write_markdown:
        markdown_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    failed = 0
    seen_ids: set[str] = set()

    for path in pdf_files:
        try:
            result = convert_pdf(
                path,
                extract_mode=config.extract_mode,
                backend=config.backend,
                mineru_tier=config.mineru_tier,
            )
            if result.doc_id in seen_ids:
                raise ValueError(f"Duplicate document id '{result.doc_id}' from {path}")
            seen_ids.add(result.doc_id)

            record = {
                "id": result.doc_id,
                "text": result.text,
                "source_path": str(result.source_path),
                "backend": result.backend,
                "extract_mode": result.extract_mode,
                "page_count": result.page_count,
            }
            if result.mineru_tier is not None:
                record["mineru_tier"] = result.mineru_tier
            append_jsonl(documents_path, record)

            if config.write_markdown:
                (markdown_dir / f"{result.doc_id}.md").write_text(
                    result.text + "\n", encoding="utf-8"
                )

            logger.info(
                "Converted %s → id=%s backend=%s mode=%s pages=%d (%d chars) preview=%r",
                path.name,
                result.doc_id,
                result.backend,
                result.extract_mode,
                result.page_count,
                len(result.text),
                preview_text(result.text),
            )
            ok += 1
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            failed += 1
            logger.error("Failed %s: %s", path, exc)

    logger.info(
        "Done. ok=%d failed=%d documents=%s",
        ok,
        failed,
        documents_path,
    )
    if ok == 0:
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
