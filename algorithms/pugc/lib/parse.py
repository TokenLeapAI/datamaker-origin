from __future__ import annotations

import re


def parse_quality(raw: str) -> int | None:
    match = re.search(r"Score:\s*([1-5])", raw, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\b([1-5])\b", raw.strip().splitlines()[-1] if raw.strip() else "")
    return int(match.group(1)) if match else None


def parse_bool(raw: str) -> bool | None:
    text = raw.strip().splitlines()[0].strip().strip(".").lower() if raw.strip() else ""
    if text.startswith("true"):
        return True
    if text.startswith("false"):
        return False
    return None


def parse_reward(raw: str) -> int | None:
    match = re.search(r"\[RESULT\]\s*([1-5])", raw, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\[([1-5])\]\s*$", raw.strip())
    if match:
        return int(match.group(1))
    match = re.search(r"\b([1-5])\b", raw.strip().splitlines()[-1] if raw.strip() else "")
    return int(match.group(1)) if match else None


def choose_pair(scored: list[dict]) -> tuple[dict, dict] | None:
    if len(scored) < 2:
        return None
    best = max(item["score"] for item in scored)
    worst = min(item["score"] for item in scored)
    highs = [item for item in scored if item["score"] == best]
    lows = [item for item in scored if item["score"] == worst]
    if best == worst:
        # Tiny-run stand-in: if the reward model cannot separate samples,
        # keep the paper length tie-break so a preference pair can still form.
        if len({item["text"] for item in scored}) < 2:
            return None
        chosen = min(scored, key=lambda item: len(item["text"]))
        rejected = max(scored, key=lambda item: len(item["text"]))
        if chosen["text"] == rejected["text"]:
            return None
        return chosen, rejected
    chosen = min(highs, key=lambda item: len(item["text"]))
    rejected = max(lows, key=lambda item: len(item["text"]))
    return chosen, rejected
