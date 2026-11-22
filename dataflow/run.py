#!/usr/bin/env python3
"""Dispatcher for DataFlow quick-run curation/synthesis pipelines."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent

PIPELINES = {
    "kb_qa": "run_kb_qa.py",
    "text_sft": "run_text_sft.py",
    "reasoning": "run_reasoning.py",
    "text2sql": "run_text2sql.py",
    "agentic_rag": "run_agentic_rag.py",
}


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "DataFlow minimal quick-run dispatcher. "
            "Pass --pipeline NAME, then the same flags as the underlying CLI "
            "(--config, --include-extra-fields, --print-llm-io)."
        )
    )
    parser.add_argument(
        "--pipeline",
        required=True,
        choices=sorted(PIPELINES),
        help="Which use-case pipeline to run",
    )
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, remainder = parse_args(argv)
    script = _PROJECT_DIR / PIPELINES[args.pipeline]
    if not script.exists():
        print(f"Pipeline script not found: {script}", file=sys.stderr)
        return 1
    # Forward remaining argv to the selected entrypoint.
    sys.argv = [str(script), *remainder]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
