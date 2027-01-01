from __future__ import annotations

import json
import re
from collections import Counter


LABELS = ("PERSON", "DATE", "LOCATION", "PHONE", "ID")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(0, max(0, len(tokens) - n + 1))}


def ngram_recall(synth_texts: list[str], gold_texts: list[str], n: int) -> float:
    gold = set()
    for text in gold_texts:
        gold |= ngrams(tokenize(text.lower()), n)
    if not gold:
        return 0.0
    synth = set()
    for text in synth_texts:
        synth |= ngrams(tokenize(text.lower()), n)
    return len(gold & synth) / len(gold)


def lexical_diversity(texts: list[str]) -> float:
    tokens = []
    for text in texts:
        tokens.extend(tokenize(text.lower()))
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def gazetteer_from_gold(gold: list[dict]) -> list[dict]:
    items = []
    seen = set()
    for row in gold:
        if row.get("split") != "train":
            continue
        for ent in row.get("entities", []):
            key = (ent["label"], ent["text"])
            if key in seen:
                continue
            seen.add(key)
            items.append({"label": ent["label"], "text": ent["text"]})
    return items


def annotate_gazetteer(text: str, gazetteer: list[dict]) -> list[dict]:
    entities = []
    occupied = [False] * len(text)
    for item in sorted(gazetteer, key=lambda row: len(row["text"]), reverse=True):
        start = 0
        needle = item["text"]
        while True:
            idx = text.find(needle, start)
            if idx < 0:
                break
            end = idx + len(needle)
            if not any(occupied[idx:end]):
                entities.append({"label": item["label"], "text": needle, "start": idx, "end": end, "source": "gazetteer"})
                for i in range(idx, end):
                    occupied[i] = True
            start = idx + 1
    entities.sort(key=lambda row: row["start"])
    return entities


def parse_llm_entities(raw: str, text: str) -> list[dict]:
    match = re.search(r"\[.*\]", raw, re.S)
    blob = match.group(0) if match else raw
    try:
        value = json.loads(blob)
    except Exception:
        return []
    entities = []
    if not isinstance(value, list):
        return []
    for item in value:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).upper()
        span = str(item.get("text", "")).strip()
        if label not in LABELS or not span:
            continue
        idx = text.find(span)
        if idx < 0:
            continue
        entities.append({"label": label, "text": span, "start": idx, "end": idx + len(span), "source": "llm"})
    return entities


def merge_entities(primary: list[dict], extra: list[dict]) -> list[dict]:
    merged = list(primary)
    occupied = []
    for ent in primary:
        occupied.append((ent["start"], ent["end"]))
    for ent in extra:
        overlap = any(not (ent["end"] <= start or ent["start"] >= end) for start, end in occupied)
        if overlap:
            continue
        merged.append(ent)
        occupied.append((ent["start"], ent["end"]))
    merged.sort(key=lambda row: row["start"])
    return merged


def chunk_words(text: str, size: int) -> list[str]:
    words = tokenize(text)
    if len(words) <= size:
        return [text]
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def entity_counts(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        for ent in row.get("entities", []):
            counts[ent["label"]] += 1
    return dict(counts)
