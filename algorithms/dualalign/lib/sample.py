from __future__ import annotations

import random
import re


def weighted_choice(rng: random.Random, items: list[dict], key: str = "weight") -> dict:
    total = sum(float(item.get(key, 1)) for item in items) or 1.0
    pick = rng.random() * total
    acc = 0.0
    for item in items:
        acc += float(item.get(key, 1))
        if pick <= acc:
            return item
    return items[-1]


def sample_persona(rng: random.Random, tables: dict, idx: int) -> dict:
    age = weighted_choice(rng, tables["age"])
    sex = weighted_choice(rng, tables["sex"])
    race = weighted_choice(rng, tables["race"])
    risks = []
    for factor in tables["risk_factors"]:
        if rng.random() < float(factor["prevalence"]):
            risks.append(factor["name"])
    return {
        "patient_id": f"syn-{idx+1}",
        "age": age["value"],
        "sex": sex["value"],
        "race": race["value"],
        "risk_factors": risks,
    }


def stage_for_year(year: int) -> str:
    if year <= -6:
        return "preclinical / remote"
    if year <= -2:
        return "prodromal"
    return "near diagnosis"


def sample_keywords(rng: random.Random, tables: dict, year: int, density: float, cap: int) -> list[dict]:
    window = "early" if year <= -6 else "mid" if year <= -2 else "late"
    base = float(tables["keyword_count"][window])
    n = max(1, min(cap, int(round(base * density))))
    chosen = []
    for _ in range(n):
        category = weighted_choice(rng, tables["category_prop"][window])
        terms = tables["lexicon"][category["value"]]
        term = rng.choice(terms)
        chosen.append({"category": category["value"], "keyword": term})
    return chosen


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\*\*", "", text or "")
    cleaned = re.sub(r"(?m)^\s*\d+\.\s*", "", cleaned)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", cleaned.strip())
    kept = []
    for part in parts:
        sentence = re.sub(r"\s+", " ", part).strip(" -")
        if len(sentence) < 24:
            continue
        if re.fullmatch(r"(subjective|objective|assessment|plan):?", sentence, flags=re.I):
            continue
        kept.append(sentence)
    return kept
