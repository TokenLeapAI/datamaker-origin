from __future__ import annotations

import json
import re
from typing import Any


class PrefixTrie:
    def __init__(self, words: list[str]):
        self.root: dict = {}
        for word in words:
            node = self.root
            for ch in word.lower():
                node = node.setdefault(ch, {})
            node["$"] = True

    def contains(self, word: str) -> bool:
        node = self.root
        for ch in (word or "").lower():
            if ch not in node:
                return False
            node = node[ch]
        return bool(node.get("$"))


def extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None


def schema_ok(record: dict, schema: dict) -> tuple[bool, str]:
    required = schema.get("required") or []
    for key in required:
        if key not in record:
            return False, f"missing:{key}"
    props = schema.get("properties") or {}
    for key, spec in props.items():
        if key not in record:
            continue
        expected = spec.get("type")
        value = record[key]
        if expected == "string" and not isinstance(value, str):
            return False, f"type:{key}"
        if expected == "array" and not isinstance(value, list):
            return False, f"type:{key}"
        if expected == "object" and not isinstance(value, dict):
            return False, f"type:{key}"
        enum = spec.get("enum")
        if enum and value not in enum:
            return False, f"enum:{key}"
    return True, "ok"


def known_map(kg: dict) -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for h, r, t in kg.get("triples", []):
        out.setdefault((h, r), set()).add(t)
    return out


def verify_record(record: dict, kg: dict, allowed: set[str], trie: PrefixTrie) -> dict:
    decisions = []
    entity = str(record.get("entity") or "")
    grounded = entity in allowed and trie.contains(entity)
    decisions.append({"span": "entity", "value": entity, "ok": grounded, "reason": "trie" if grounded else "ungrounded"})
    facts = record.get("facts") or []
    known = known_map(kg)
    functional = set(kg.get("functional_relations") or [])
    rollback = False
    blacklist = []
    if not isinstance(facts, list):
        return {"ok": False, "rollback": True, "decisions": decisions, "blacklist": [], "reason": "facts_type"}
    for fact in facts:
        if not isinstance(fact, dict):
            decisions.append({"span": "fact", "ok": False, "reason": "fact_type"})
            rollback = True
            continue
        rel = str(fact.get("relation") or "")
        tail = str(fact.get("tail") or "")
        in_trie = tail in allowed and trie.contains(tail)
        triple = (entity, rel, tail)
        known_tails = known.get((entity, rel), set())
        contradicts = rel in functional and known_tails and tail not in known_tails
        if contradicts:
            decisions.append({"span": "fact", "triple": list(triple), "ok": False, "reason": "functional_contradiction"})
            rollback = True
            blacklist.append(tail)
        elif not in_trie:
            decisions.append({"span": "fact", "triple": list(triple), "ok": False, "reason": "ungrounded_tail"})
            rollback = True
            blacklist.append(tail)
        else:
            reason = "in_closure" if tail in known_tails else "owa_accept"
            decisions.append({"span": "fact", "triple": list(triple), "ok": True, "reason": reason})
    attrs = record.get("attributes") or []
    known_attrs = set(kg.get("attributes") or [])
    bad_attrs = [a for a in attrs if a not in known_attrs]
    if bad_attrs:
        decisions.append({"span": "attributes", "ok": False, "reason": "unknown_attribute", "hits": bad_attrs})
        rollback = True
    exclusive = kg.get("exclusive_groups") or []
    for group in exclusive:
        hits = [a for a in attrs if a in group]
        if len(hits) > 1:
            decisions.append({"span": "attributes", "ok": False, "reason": "disjointness", "hits": hits})
            rollback = True
    ok = grounded and not rollback
    return {"ok": ok, "rollback": rollback or not grounded, "decisions": decisions, "blacklist": blacklist}
