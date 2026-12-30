from __future__ import annotations

import re

TRIPLET_RE = re.compile(
    r"\(<S>\s*(.*?)\s*\|\s*<P>\s*(.*?)\s*\|\s*<O>\s*(.*?)\s*\)",
    flags=re.I | re.S,
)


def parse_triplets(raw: str) -> list[dict]:
    triplets = []
    seen = set()
    for subject, predicate, obj in TRIPLET_RE.findall(raw or ""):
        item = {
            "subject": " ".join(subject.split()),
            "predicate": " ".join(predicate.split()),
            "object": " ".join(obj.split()),
        }
        key = (item["subject"].lower(), item["predicate"].lower(), item["object"].lower())
        if not item["subject"] or not item["predicate"] or not item["object"] or key in seen:
            continue
        seen.add(key)
        item["triplet"] = f"(<S> {item['subject']}| <P> {item['predicate']}| <O> {item['object']})"
        triplets.append(item)
    return triplets


def linearize(triplets: list[dict]) -> str:
    return ", ".join(item["triplet"] for item in triplets)
