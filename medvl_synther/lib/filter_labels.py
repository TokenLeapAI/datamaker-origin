"""Biomedica-style label pre-filter (from upstream curate_data_json_mp_wholeset.py)."""

from __future__ import annotations

from typing import Any

CLIN_SECONDARIES = {
    "x-ray radiography",
    "optical coherence tomography",
    "endoscopy",
    "intraoral imaging",
    "angiography",
    "procedural image",
    "skull",
    "patient photo",
    "functional magnetic resonance",
    "magnetic resonance",
    "eye",
    "mammography",
    "electrocardiography",
    "clinical imaging",
    "skin lesion",
    "ultrasound",
    "specimen",
    "computerized tomography",
    "laryngoscopy",
    "teeth",
    "intraoperative image",
    "surgical procedure",
    "brain",
}

MICRO_ALLOWED_SECONDARY = {"light microscopy"}


def _norm_labels(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = [str(value)]
    return {str(item).strip().lower() for item in items if str(item).strip()}


def label_allowed(record: dict) -> tuple[bool, str]:
    """Return (keep, reason). Matches upstream primary/secondary allowlist."""
    primary = _norm_labels(record.get("image_primary_label"))
    secondary = _norm_labels(record.get("image_secondary_label"))

    if "clinical imaging" in primary:
        hit = secondary & CLIN_SECONDARIES
        if hit:
            return True, f"clinical:{sorted(hit)[0]}"
        return False, "clinical_imaging_without_allowed_secondary"

    if "microscopy" in primary:
        hit = secondary & MICRO_ALLOWED_SECONDARY
        if hit:
            return True, f"microscopy:{sorted(hit)[0]}"
        return False, "microscopy_without_light_microscopy"

    return False, "primary_label_not_allowed"


def filter_figures(records: list[dict], *, max_samples: int) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    dropped: list[dict] = []
    for record in records:
        ok, reason = label_allowed(record)
        if not ok:
            dropped.append({**record, "_drop_reason": reason})
            continue
        enriched = dict(record)
        enriched["_keep_reason"] = reason
        kept.append(enriched)
    return kept[:max_samples], dropped
