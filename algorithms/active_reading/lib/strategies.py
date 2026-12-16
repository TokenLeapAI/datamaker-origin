"""Strategy-generation prompt builders."""

from __future__ import annotations

from pathlib import Path

from lib.io_utils import fill_prompt_template, load_text_prompt


def load_strategy_template(*, mode: str, agnostic_path: Path, specific_path: Path) -> str:
    if mode == "agnostic":
        return load_text_prompt(agnostic_path)
    if mode == "specific":
        return load_text_prompt(specific_path)
    raise ValueError(f"Unknown strategy mode: {mode}")


def build_strategy_prompt(template: str, *, chunk: str) -> str:
    return fill_prompt_template(template, chunk=chunk)
