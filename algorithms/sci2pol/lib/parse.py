"""Parse LLM judge JSON and polished brief responses."""

from __future__ import annotations

import json
import re
from typing import Any

COARSE_SCORE_KEYS = (
    "relevance",
    "depth_of_discussion",
    "policy_connection",
    "citation_frequency_emphasis",
)
FINE_SCORE_KEYS = COARSE_SCORE_KEYS + ("doc_similarity",)

BRIEF_SECTION_HEADERS = (
    "Policy Problem",
    "Scientific Research Findings",
    "Scientific Research Study Methods",
    "Policy Implications",
)


def _extract_json_blob(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty LLM response")

    # Prefer fenced JSON if present.
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Find first JSON object or array substring.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        end = stripped.rfind(closer)
        if start >= 0 and end > start:
            candidate = stripped[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    raise ValueError("Could not parse JSON from LLM response")


def _normalize_verdict_payload(raw: Any) -> dict:
    if isinstance(raw, list):
        if not raw:
            raise ValueError("Empty JSON array from judge")
        raw = raw[0]
    if not isinstance(raw, dict):
        raise ValueError("Judge response must be a JSON object")
    return raw


def _normalize_scores(scores: Any, *, required_keys: tuple[str, ...]) -> dict[str, int]:
    if not isinstance(scores, dict):
        raise ValueError("Judge 'scores' must be an object")
    cleaned: dict[str, int] = {}
    for key in required_keys:
        if key not in scores:
            raise ValueError(f"Missing score key '{key}'")
        value = scores[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Score '{key}' must be a number")
        ivalue = int(value)
        if ivalue < 0 or ivalue > 5:
            raise ValueError(f"Score '{key}' must be in 0..5, got {ivalue}")
        cleaned[key] = ivalue
    return cleaned


def parse_judge_response(
    text: str,
    *,
    require_doc_similarity: bool,
) -> dict:
    """Return ``{verdict, scores, justification}`` from a coarse/fine judge reply."""
    payload = _normalize_verdict_payload(_extract_json_blob(text))
    verdict_raw = payload.get("verdict")
    if not isinstance(verdict_raw, str):
        raise ValueError("Judge 'verdict' must be a string")
    verdict = verdict_raw.strip()
    # Accept common variants.
    verdict_norm = verdict.lower()
    if verdict_norm in {"yes", "y", "true"}:
        verdict = "Yes"
    elif verdict_norm in {"no", "n", "false"}:
        verdict = "No"
    else:
        raise ValueError(f"Judge verdict must be Yes/No, got {verdict_raw!r}")

    keys = FINE_SCORE_KEYS if require_doc_similarity else COARSE_SCORE_KEYS
    scores = _normalize_scores(payload.get("scores"), required_keys=keys)
    justification = payload.get("justification", "")
    if justification is None:
        justification = ""
    if not isinstance(justification, str):
        raise ValueError("Judge 'justification' must be a string")
    return {
        "verdict": verdict,
        "scores": scores,
        "justification": justification.strip(),
    }


def validate_polished_brief(text: str) -> str | None:
    """Return cleaned brief text if all four section headers are present; else None."""
    cleaned = text.strip()
    if not cleaned:
        return None
    # Drop accidental fences.
    fence = re.search(r"```(?:markdown|md|text)?\s*([\s\S]*?)```", cleaned, flags=re.I)
    if fence:
        cleaned = fence.group(1).strip()
    lower = cleaned.lower()
    for header in BRIEF_SECTION_HEADERS:
        if header.lower() not in lower:
            return None
    return cleaned
