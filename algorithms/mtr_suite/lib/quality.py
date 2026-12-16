"""Online LLM stand-ins for NVIDIA quality + FineWeb-EDU classifiers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from lib.io_utils import fill_prompt_template

QUALITY_LEVELS = ("Low", "Medium", "High")
QUALITY_RANK = {"Low": 0, "Medium": 1, "High": 2}

THINK_SPLIT = "\n</think>\n\n"
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class QualityEduScore:
    quality: str
    edu_score: int


def build_quality_edu_prompt(template: str, *, text: str) -> str:
    return fill_prompt_template(template, TEXT=text.strip())


def _strip_think(text: str) -> str:
    if THINK_SPLIT in text:
        return text.split(THINK_SPLIT)[-1].strip()
    return text.strip()


def parse_quality_edu_response(raw: str) -> QualityEduScore | None:
    """Parse ``{"quality": "...", "edu_score": N}`` from a model response."""
    text = _strip_think(raw)
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    payload = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = JSON_OBJECT_RE.search(text)
        if match:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        else:
            return None

    if not isinstance(payload, dict):
        return None

    quality_raw = payload.get("quality")
    edu_raw = payload.get("edu_score")
    if not isinstance(quality_raw, str):
        return None
    quality = quality_raw.strip().capitalize()
    if quality not in QUALITY_RANK:
        # Accept exact case variants already handled; also "high" etc.
        quality_lookup = {k.lower(): k for k in QUALITY_RANK}
        quality = quality_lookup.get(quality_raw.strip().lower(), "")
        if quality not in QUALITY_RANK:
            return None

    if isinstance(edu_raw, bool) or not isinstance(edu_raw, (int, float)):
        return None
    edu_score = int(round(float(edu_raw)))
    if edu_score < 0 or edu_score > 5:
        return None
    return QualityEduScore(quality=quality, edu_score=edu_score)


def passes_quality_edu_thresholds(
    score: QualityEduScore,
    *,
    min_quality: str,
    min_edu_score: int,
) -> bool:
    if min_quality not in QUALITY_RANK:
        raise ValueError(f"Unknown min_quality '{min_quality}'")
    if score.quality not in QUALITY_RANK:
        return False
    if QUALITY_RANK[score.quality] < QUALITY_RANK[min_quality]:
        return False
    return score.edu_score >= min_edu_score
