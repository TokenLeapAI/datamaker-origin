from __future__ import annotations

import json
import re
from collections import defaultdict


def clean_docs(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_json(raw: str):
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.S)
    blob = fence.group(1) if fence else text
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = blob.find(opener), blob.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(blob[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def parse_traces(raw: str) -> list[dict]:
    obj = extract_json(raw)
    if isinstance(obj, dict) and "sources" in obj:
        obj = obj["sources"]
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list):
        return []
    rows = []
    for item in obj:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source") or item.get("S") or "").strip()
        if not source:
            continue
        try:
            conf = float(item.get("confidence", item.get("C", 0.0)))
        except (TypeError, ValueError):
            conf = 0.0
        if conf > 1:
            conf = conf / 100.0 if conf <= 100 else 1.0
        rows.append(
            {
                "source": source,
                "relation": str(item.get("relation") or item.get("R") or "derived"),
                "confidence": max(0.0, min(1.0, conf)),
                "evidence": str(item.get("evidence") or item.get("E") or ""),
            }
        )
    return rows


def ngrams(text: str, n: int) -> set[str]:
    toks = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_englishish(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    ascii_letters = [ch for ch in letters if ("a" <= ch.lower() <= "z")]
    return len(ascii_letters) / len(letters) >= 0.8


ALIASES = {
    "alpaca": "tatsu-lab/alpaca",
    "stanford alpaca": "tatsu-lab/alpaca",
    "gsm8k": "openai/gsm8k",
    "wizardlm evol": "WizardLM/WizardLM_evol_instruct_V2_196k",
    "wizardlm_evol": "WizardLM/WizardLM_evol_instruct_V2_196k",
}


MODEL_HINTS = ("davinci", "gpt-", "gpt3", "gpt4", "llama", "claude", "gemini", "qwen")


def looks_like_model(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in MODEL_HINTS) and "/" not in name


def canonicalize(name: str) -> str:
    key = re.sub(r"\s+", " ", name.strip().lower())
    return ALIASES.get(key, name.strip())


def year_of(date: str) -> int:
    m = re.search(r"(20\d{2}|19\d{2})", date or "")
    return int(m.group(1)) if m else 0
