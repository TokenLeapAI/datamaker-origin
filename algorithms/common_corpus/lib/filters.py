"""Collection-specific filters (esp. Open Code; paper §4.4)."""

from __future__ import annotations

import re

# Paper: removed SVG, CSV, JSON, JSON5, JSONLD, python-traceback, unity3d-asset,
# numpy, http, and similar non-informative extensions.
REJECTED_CODE_EXTENSIONS = {
    "svg",
    "csv",
    "json",
    "json5",
    "jsonld",
    "python-traceback",
    "unity3d-asset",
    "numpy",
    "http",
}

_CRLF_RE = re.compile(r"\r+\n")


def normalize_newlines(text: str) -> str:
    """Replace sequences of ``[\\r]+\\n`` with ``\\n`` (paper §4.4)."""
    return _CRLF_RE.sub("\n", text)


def digit_density(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(1 for ch in text if ch.isdigit())
    return digits / len(text)


def apply_collection_filters(
    doc: dict,
    *,
    digit_density_threshold: float,
) -> tuple[bool, str, dict]:
    """Return (keep, reason, updated_doc)."""
    updated = dict(doc)
    updated["text"] = normalize_newlines(str(updated.get("text", "")))

    collection = updated.get("collection")
    if collection == "open_code":
        ext = str(updated.get("file_ext", "")).strip().lower().lstrip(".")
        if ext in REJECTED_CODE_EXTENSIONS:
            return False, f"rejected_code_extension:{ext}", updated
        density = digit_density(updated["text"])
        updated["digit_density"] = density
        if density >= digit_density_threshold:
            return (
                False,
                f"digit_density>={digit_density_threshold}:{density:.3f}",
                updated,
            )

    return True, "passed_collection_filters", updated
