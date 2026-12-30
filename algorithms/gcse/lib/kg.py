from __future__ import annotations

import json
import re
from collections import defaultdict


def parse_json_obj(raw: str) -> dict:
    text = raw.strip()
    fence = re.search(r"\{.*\}", text, re.S)
    if fence:
        text = fence.group(0)
    text = text.replace("'", '"')
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_generated_text(raw: str) -> str:
    obj = parse_json_obj(raw)
    for key in ("text", "polish", "ori"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    cleaned = raw.strip().strip('"')
    return cleaned


def extract_entities(parsed: dict, source: str) -> list[dict]:
    ents = []
    for item in parsed.get("entities") or []:
        if isinstance(item, dict) and item.get("entity"):
            ents.append(
                {
                    "text": str(item.get("entity")).strip(),
                    "type": str(item.get("type") or "entity").strip(),
                    "quantity": item.get("quantity"),
                }
            )
    subject = parsed.get("suject") or parsed.get("subject") or []
    if isinstance(subject, list):
        for item in subject:
            if isinstance(item, dict) and item.get("text"):
                ents.append(
                    {
                        "text": str(item.get("text")).strip(),
                        "type": str(item.get("type") or "person").strip(),
                        "quantity": item.get("quantity"),
                    }
                )
    if not ents:
        for tok in re.findall(r"\b[A-Z][a-z]+\b|\b\d+\b", source):
            ents.append({"text": tok, "type": "entity", "quantity": tok if tok.isdigit() else None})
    # unique by text
    seen, out = set(), []
    for ent in ents:
        key = ent["text"].lower()
        if key and key not in seen:
            seen.add(key)
            out.append(ent)
    return out


def build_kg(rows: list[dict]) -> dict:
    nodes = {}
    hard, soft = [], []
    type_index = defaultdict(set)
    for row in rows:
        texts = []
        for ent in row.get("entities") or []:
            key = ent["text"].lower()
            nodes[key] = ent
            type_index[ent["type"]].add(key)
            hard.append([key, f"type:{ent['type']}"])
            if ent.get("quantity") not in (None, ""):
                hard.append([key, f"qty:{ent['quantity']}"])
            texts.append(key)
        for i, a in enumerate(texts):
            for b in texts[i + 1 :]:
                soft.append([a, b])
    return {
        "nodes": nodes,
        "hard_edges": hard,
        "soft_edges": soft,
        "type_index": {k: sorted(v) for k, v in type_index.items()},
    }


def replacement_for(entity: dict, kg: dict, source_entities: list[dict]) -> str | None:
    etype = entity.get("type")
    current = entity["text"].lower()
    candidates = [n for n in kg.get("type_index", {}).get(etype, []) if n != current]
    source_keys = {e["text"].lower() for e in source_entities}
    neighbors = set()
    for a, b in kg.get("soft_edges") or []:
        if a == current:
            neighbors.add(b)
        if b == current:
            neighbors.add(a)
    preferred = [c for c in candidates if c not in source_keys]
    pool = preferred or candidates
    if not pool:
        return None
    return kg["nodes"][pool[0]]["text"]


def jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
