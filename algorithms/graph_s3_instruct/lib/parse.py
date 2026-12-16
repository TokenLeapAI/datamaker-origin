"""Parse Appendix B Thought Process + Action Decision responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


VALID_ACTIONS = ("Explore Entity", "Choose Relation", "Finish")


@dataclass(frozen=True)
class ParsedAction:
    thought: str
    action: str
    objects: list[str]


_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.IGNORECASE | re.DOTALL,
)
# Non-greedy fence can fail on nested braces; also try a looser match.
_JSON_FENCE_LOOSE_RE = re.compile(
    r"```(?:json)?\s*(\{[\s\S]*\})\s*```",
    re.IGNORECASE,
)
_ACTION_BLOCK_RE = re.compile(
    r"Action Decision:\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_THOUGHT_RE = re.compile(
    r"Thought Process:\s*(.*?)(?:Action Decision:|$)",
    re.IGNORECASE | re.DOTALL,
)


def _extract_json_object(text: str) -> dict | None:
    candidates: list[str] = []
    for pattern in (_JSON_FENCE_RE, _JSON_FENCE_LOOSE_RE):
        fence = pattern.search(text)
        if fence:
            candidates.append(fence.group(1))
    # Bare object: find first { ... } spanning Action/Objects keys.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    # Models sometimes emit smart quotes
    normalized_candidates = []
    for candidate in candidates:
        normalized_candidates.append(candidate)
        normalized_candidates.append(
            candidate.replace("“", '"').replace("”", '"').replace("’", "'")
        )
    for candidate in normalized_candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (
            "Action" in obj or "action" in obj or "Objects" in obj or "objects" in obj
        ):
            return obj
    return None


def parse_agent_response(raw: str) -> ParsedAction | None:
    if not raw or not raw.strip():
        return None
    thought_match = _THOUGHT_RE.search(raw)
    thought = thought_match.group(1).strip() if thought_match else ""

    decision_region = raw
    action_match = _ACTION_BLOCK_RE.search(raw)
    if action_match:
        decision_region = action_match.group(1)

    obj = _extract_json_object(decision_region) or _extract_json_object(raw)
    if obj is None:
        return None

    action_raw = obj.get("Action") or obj.get("action")
    objects_raw = obj.get("Objects") if "Objects" in obj else obj.get("objects")
    if not isinstance(action_raw, str) or not action_raw.strip():
        return None
    action = action_raw.strip()
    # Normalize common variants
    lowered = action.casefold()
    for valid in VALID_ACTIONS:
        if lowered == valid.casefold():
            action = valid
            break
    else:
        return None

    if objects_raw is None:
        objects: list[str] = []
    elif isinstance(objects_raw, list):
        objects = [str(x).strip() for x in objects_raw if str(x).strip()]
    elif isinstance(objects_raw, str) and objects_raw.strip():
        objects = [objects_raw.strip()]
    else:
        return None

    if action != "Finish" and not objects:
        return None
    if action == "Finish" and not objects:
        return None

    return ParsedAction(thought=thought, action=action, objects=objects)
