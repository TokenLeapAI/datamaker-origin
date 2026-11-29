"""Parse / clean teacher generations for SynthesizRR task inversion."""

from __future__ import annotations

import re

_PREFIXES = (
    "summary:",
    "rewritten article:",
    "here is a summary",
    "here's a summary",
    "here is the summary",
)


def parse_synthetic_text(
    raw: str,
    *,
    rejection_phrase: str,
) -> str | None:
    """
    Clean LLM output into a single synthetic covariate.

    Returns None if empty or if the model refused (rejection phrase).
    """
    text = (raw or "").strip()
    if not text:
        return None

    rejection = rejection_phrase.strip().lower()
    if rejection and rejection in text.lower():
        return None

    # Drop common chat wrappers / prefixes.
    lowered = text.lower()
    for prefix in _PREFIXES:
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            lowered = text.lower()
            break

    # Stop at follow-on prompt leakage from few-shot templates.
    for marker in (
        "\nNews Article:",
        "\nProduct details:",
        "\nWrite a summary",
        "\nRewrite the above",
    ):
        if marker in text:
            text = text.split(marker, 1)[0].strip()

    # Prefer the first non-empty paragraph for AG News-style one/two sentence summaries.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paragraphs:
        text = paragraphs[0]

    # Collapse whitespace.
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"\n+", " ", text).strip()

    if len(text) < 3:
        return None
    return text
