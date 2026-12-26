from __future__ import annotations

import json
import re
from typing import Any

_WORD = re.compile(r"[A-Za-z']+")


def strip_think(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I).strip()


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
            try:
                return json.loads(blob[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text or "")]


def inflections(word: str) -> set[str]:
    w = word.lower()
    forms = {w, w + "s", w + "es", w + "ed", w + "ing", w + "d"}
    if w.endswith("e"):
        forms.update({w[:-1] + "ing", w + "d"})
    if w.endswith("y") and len(w) > 1:
        forms.add(w[:-1] + "ies")
        forms.add(w[:-1] + "ied")
    irregular = {
        "stand": {"stood", "stands", "standing"},
        "ride": {"rode", "ridden", "rides", "riding"},
        "run": {"ran", "runs", "running"},
        "sit": {"sat", "sits", "sitting"},
        "eat": {"ate", "eaten", "eats", "eating"},
        "grow": {"grew", "grown", "grows", "growing"},
    }
    forms.update(irregular.get(w, set()))
    return forms


def covers_keywords(sentence: str, keywords: list[str]) -> bool:
    tokens = set(tokenize(sentence))
    for kw in keywords:
        forms = inflections(kw)
        if tokens.isdisjoint(forms) and kw.lower() not in (sentence or "").lower():
            return False
    return True


def word_count(sentence: str) -> int:
    return len(tokenize(sentence))


def parse_added_keywords(text: str, seed: list[str], n: int) -> list[str]:
    blob = strip_think(text)
    line = blob.splitlines()[-1] if blob else ""
    if ":" in line and len(line) < 80:
        line = line.split(":")[-1]
    parts = [p.strip().lower() for p in re.split(r"[,;\n]", line) if p.strip()]
    seed_set = {s.lower() for s in seed}
    out = []
    for part in parts:
        token = re.sub(r"[^a-z]", "", part)
        if token and token not in seed_set and token not in out:
            out.append(token)
        if len(out) >= n:
            break
    return out


def split_sentences(text: str, n: int) -> list[str]:
    blob = strip_think(text)
    if "\t" in blob:
        parts = [p.strip() for p in blob.split("\t")]
    else:
        parts = [p.strip(" -*\t") for p in re.split(r"\n+", blob) if p.strip()]
        parts = [re.sub(r"^\d+[\).\:]\s*", "", p) for p in parts]
    cleaned = []
    for part in parts:
        sent = part.strip()
        if sent and not sent.lower().startswith("let's think"):
            cleaned.append(sent)
    return cleaned[:n]


def parse_cot_sentence(text: str) -> str:
    blob = strip_think(text)
    lines = [ln.strip() for ln in blob.splitlines() if ln.strip()]
    for line in reversed(lines):
        if line.lower().startswith("let's think"):
            continue
        if len(tokenize(line)) >= 3:
            return re.sub(r"^(sentence|output)\s*:\s*", "", line, flags=re.I)
    return lines[-1] if lines else ""


def parse_scores(text: str, n: int) -> list[int]:
    data = extract_json(text)
    scores = []
    if isinstance(data, dict):
        scores = data.get("scores") or []
    elif isinstance(data, list):
        scores = data
    out = []
    for item in scores:
        try:
            val = int(item)
        except (TypeError, ValueError):
            val = 1
        out.append(min(10, max(1, val)))
    while len(out) < n:
        out.append(1)
    return out[:n]
