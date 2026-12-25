from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
EMAIL = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+")
PHONE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")


def strip_think(text: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I)
    return text.strip()


def _try_load(snippet: str) -> Any:
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", snippet)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return None


def extract_json(text: str) -> Any:
    if not text:
        return None
    cleaned = strip_think(text)
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.I)
    blobs = [c.strip() for c in fenced] + [cleaned, text.strip()]
    for blob in blobs:
        obj_at = blob.find("{")
        arr_at = blob.find("[")
        order = (("{", "}"), ("[", "]"))
        if arr_at != -1 and (obj_at == -1 or arr_at < obj_at):
            order = (("[", "]"), ("{", "}"))
        for opener, closer in order:
            start = blob.find(opener)
            end = blob.rfind(closer)
            if start == -1 or end <= start:
                continue
            loaded = _try_load(blob[start : end + 1])
            if loaded is not None:
                return loaded
    return None


def token_cosine(a: str, b: str) -> float:
    ca = Counter(_TOKEN.findall((a or "").lower()))
    cb = Counter(_TOKEN.findall((b or "").lower()))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[t] * cb[t] for t in ca if t in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def dedup_texts(rows: list[dict], key: str, threshold: float) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    dropped: list[dict] = []
    for row in rows:
        text = str(row.get(key) or "")
        dup_of = None
        sim = 0.0
        for prev in kept:
            sim = token_cosine(text, str(prev.get(key) or ""))
            if sim > threshold:
                dup_of = prev.get("id")
                break
        if dup_of:
            dropped.append({"id": row.get("id"), "dup_of": dup_of, "cosine": round(sim, 4)})
        else:
            kept.append(row)
    return kept, dropped


def has_pii(text: str) -> bool:
    blob = text or ""
    return bool(EMAIL.search(blob) or PHONE.search(blob))


def parse_pass_fail(text: str) -> str:
    blob = strip_think(text).upper()
    if "\\BOXED{FAIL}" in blob or "BOXED{FAIL}" in blob or re.search(r"\bFAIL\b", blob):
        if "\\BOXED{PASS}" in blob or "BOXED{PASS}" in blob:
            # Prefer the last boxed decision.
            last_fail = max(blob.rfind("FAIL"), -1)
            last_pass = max(blob.rfind("PASS"), -1)
            return "FAIL" if last_fail > last_pass else "PASS"
        return "FAIL"
    if "PASS" in blob:
        return "PASS"
    return "FAIL"
