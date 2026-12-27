from __future__ import annotations

import json
import re
from typing import Any


def extract_json(raw: str) -> Any:
    text = (raw or "").strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        return json.loads(match.group(0))
    raise ValueError("no JSON found")


def as_dict(payload: Any) -> dict:
    return payload if isinstance(payload, dict) else {}


def is_reasoning(raw: str) -> bool:
    text = (raw or "")
    if "<Reasoning>" in text and "<Memorization>" not in text:
        return True
    if text.strip().endswith("<Reasoning>") or text.strip() == "<Reasoning>":
        return True
    return "<Reasoning>" in text and text.rfind("<Reasoning>") > text.rfind("<Memorization>")


def parse_synth(raw: str) -> dict | None:
    try:
        payload = as_dict(extract_json(raw))
    except Exception:  # noqa: BLE001
        payload = {}
    question = str(payload.get("question") or "").strip()
    options = payload.get("options")
    if not question:
        question = (raw or "").strip()
    if isinstance(options, dict):
        options = [f"{k}. {v}" for k, v in options.items()]
    if not isinstance(options, list):
        options = re.findall(r"(?m)^\s*[A-E][\.\)]\s+.+$", raw or "")
    options = [str(x).strip() for x in options if str(x).strip()]
    if not question or len(options) < 2:
        return None
    return {"question": question, "options": options, "raw": raw}


def extract_choice(raw: str) -> str | None:
    text = raw or ""
    patterns = [
        r"[Tt]he answer is\s*\[?([A-E])\]?",
        r"[Ff]inal answer(?: is)?:?\s*\**([A-E])",
        r"Answer:\s*([A-E])\b",
    ]
    for pat in patterns:
        match = re.search(pat, text)
        if match:
            return match.group(1).upper()
    letters = re.findall(r"\b([A-E])\b", text)
    return letters[-1].upper() if letters else None
