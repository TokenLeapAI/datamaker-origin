from __future__ import annotations

import json
import re
from typing import Any


TOPIC_ALIASES = {
    "Reassessment": "Reassessments",
    "Reassess": "Reassessments",
    "Procedures": "Take Interventions",
    "Take Procedures": "Take Interventions",
    "Procedure": "Take Interventions",
    "Medicines": "Take Interventions",
    "Take Medicines": "Take Interventions",
    "Medication": "Take Interventions",
    "Take Medication": "Take Interventions",
    "Interventions": "Take Interventions",
    "Vital Signs": "Take Vital Signs",
    "Vitals": "Take Vital Signs",
    "Take Vitals": "Take Vital Signs",
    "HPI": "History of Present Illness",
    "Sample": "History of Present Illness",
    "Response Test": "Responsiveness Exam",
    "Exit to Protocol:": "Exit to Protocol",
}


def strip_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    return text.strip()


def between_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text or "", flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_json_value(text: str) -> Any:
    blob = strip_fences(text)
    tagged = between_tag(blob, "plan")
    if tagged:
        blob = tagged
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        start = blob.find(opener)
        end = blob.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(blob[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found")


def parse_plan(text: str) -> list[dict]:
    data = extract_json_value(text)
    if isinstance(data, dict):
        data = data.get("plan") or data.get("items") or []
    if not isinstance(data, list):
        raise ValueError("plan is not a list")
    items = []
    for row in data:
        if not isinstance(row, dict):
            continue
        topic = str(row.get("topic") or "").strip()
        if not topic:
            continue
        evidence = row.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        items.append(
            {
                "topic": TOPIC_ALIASES.get(topic, topic),
                "micro_intent": str(row.get("micro_intent") or "").strip(),
                "speaker": str(row.get("speaker") or "").strip(),
                "evidence": [str(x).strip() for x in evidence if str(x).strip()],
            }
        )
    if not items:
        raise ValueError("empty plan")
    return items


def parse_concepts(text: str) -> list[str]:
    data = extract_json_value(text)
    if isinstance(data, dict):
        data = data.get("concepts") or data.get("items") or []
    if not isinstance(data, list):
        raise ValueError("concepts are not a list")
    out = []
    seen = set()
    for item in data:
        text_item = " ".join(str(item).strip().split())
        key = text_item.lower()
        if text_item and key not in seen:
            seen.add(key)
            out.append(text_item)
    return out


def parse_approved(text: str) -> tuple[bool, str]:
    approved = between_tag(text, "approved").strip().lower()
    critique = between_tag(text, "critique")
    ok = approved in {"true", "1", "yes"}
    return ok, critique or strip_fences(text)


def parse_yesno(text: str) -> bool:
    blob = strip_fences(text).strip().lower()
    if blob in {"true", "yes", "1"}:
        return True
    if blob in {"false", "no", "0"}:
        return False
    if "true" in blob and "false" not in blob:
        return True
    return False


LINE_RE = re.compile(
    r"^(?:(\d+)\.\s*)?(.+?);\s*(.+?);\s*([^:]+):\s*(.+)$"
)


def parse_dialogue(text: str) -> list[dict]:
    blob = between_tag(text, "dialogue") or strip_fences(text)
    items = []
    for raw in blob.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = LINE_RE.match(line)
        if not match:
            continue
        topic = match.group(2).strip()
        topic = TOPIC_ALIASES.get(topic, topic)
        items.append(
            {
                "idx": int(match.group(1) or len(items) + 1),
                "topic": topic,
                "micro_intent": match.group(3).strip(),
                "role": match.group(4).strip(),
                "utterance": match.group(5).strip(),
            }
        )
    return items


def dialogue_to_text(items: list[dict]) -> str:
    lines = []
    for i, item in enumerate(items, start=1):
        lines.append(
            f"{i}. {item['topic']}; {item.get('micro_intent') or 'step'}; "
            f"{item.get('role') or 'Medic'}: {item.get('utterance') or ''}"
        )
    return "\n".join(lines)
