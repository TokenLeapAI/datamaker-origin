"""Instantiation prompt builders and light response cleanup."""

from __future__ import annotations

import re

from lib.io_utils import fill_prompt_template

_PREAMBLE_RE = re.compile(
    r"^(?:here(?:'s| is| are)|sure[,!]?\s+here(?:'s| is| are))[^\n]*\n+",
    re.IGNORECASE,
)


def build_instantiate_prompt(template: str, *, strategy: str, chunk: str) -> str:
    return fill_prompt_template(template, strategy=strategy, chunk=chunk)


def clean_instantiated_text(text: str) -> tuple[str, bool]:
    """Strip light chat preamble; paper asks the model to apply the strategy directly.

    Returns (cleaned_text, preamble_stripped).
    """
    cleaned = text.strip()
    stripped, n = _PREAMBLE_RE.subn("", cleaned, count=1)
    cleaned = stripped.strip()
    return cleaned, n > 0
