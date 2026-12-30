from __future__ import annotations

import json
import re
from typing import Any

PREFIXES = (
    "here is a paraphrased version:",
    "paraphrased text:",
    "here are the questions and answers based on the provided text:",
)


def parse_quality(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    try:
        score = int(obj.get("score"))
    except (TypeError, ValueError):
        return None
    return {"score": max(0, min(5, score)), "reason": str(obj.get("reason") or "")}


def parse_qa_pairs(text: str) -> list[dict[str, str]]:
    pairs = []
    pattern = re.compile(
        r"Question:\s*(.*?)\s*Answer:\s*(.*?)(?=(?:\n\s*-?\s*Question:)|\Z)",
        flags=re.S | re.I,
    )
    for match in pattern.finditer(text):
        question = re.sub(r"\s+", " ", match.group(1)).strip(" -")
        answer = re.sub(r"\s+", " ", match.group(2)).strip(" -")
        if question and answer:
            pairs.append({"question": question, "answer": answer})
    return pairs


def clean_synthetic(text: str) -> str:
    out = text.strip()
    out = out.replace("**", "")
    lowered = out.lower()
    for prefix in PREFIXES:
        if lowered.startswith(prefix):
            out = out[len(prefix) :].strip()
            lowered = out.lower()
    if (out.startswith('"') and out.endswith('"')) or (out.startswith("'") and out.endswith("'")):
        out = out[1:-1].strip()
    return out


def is_incomplete(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith(("...", "…", ",", ";", ":")):
        return True
    return False
