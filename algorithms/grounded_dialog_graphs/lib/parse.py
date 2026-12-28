from __future__ import annotations

import json
import re
from typing import Any

EDGE_RE = re.compile(r"(\d+)(?:\[[^\]]*\])?\s*--\s*([A-Za-z_]+)\s*-->\s*(\d+)")
MERMAID_RE = re.compile(r"(\d+)(?:\[[^\]]*\])?\s*-->\s*\|?\s*([A-Za-z_ ]+?)\s*\|?\s*(\d+)")


def extract_json(text: str) -> Any:
    blob = (text or "").strip()
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", blob, flags=re.IGNORECASE).strip()
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = blob.find(opener)
        end = blob.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(blob[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON")


def parse_statements(text: str) -> list[dict]:
    data = extract_json(text)
    if isinstance(data, dict):
        data = data.get("statements") or data.get("nodes") or []
    if not isinstance(data, list):
        raise ValueError("statements not a list")
    out = []
    for item in data:
        if not isinstance(item, dict):
            continue
        stmt = str(item.get("text") or "").strip()
        typ = str(item.get("type") or "claim").strip().lower()
        if stmt:
            out.append({"text": stmt, "type": typ})
    if not out:
        raise ValueError("empty statements")
    return out


def parse_edges(text: str) -> list[dict]:
    edges = []
    seen = set()
    blob = text or ""
    for regex in (EDGE_RE, MERMAID_RE):
        for match in regex.finditer(blob):
            src, rel, dst = int(match.group(1)), match.group(2).strip().replace(" ", "_"), int(match.group(3))
            key = (src, rel.lower(), dst)
            if key in seen:
                continue
            seen.add(key)
            edges.append({"src": src, "rel": rel, "dst": dst})
    return edges


def parse_chosen(text: str) -> list[int]:
    data = extract_json(text)
    rows = data.get("chosen_nodes") if isinstance(data, dict) else data
    ids = []
    for item in rows or []:
        if isinstance(item, dict):
            ids.append(int(item.get("idx")))
        else:
            ids.append(int(item))
    return ids


def parse_keep(text: str) -> bool:
    try:
        data = extract_json(text)
        value = data.get("keep")
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes"}
    except Exception:
        return "false" not in (text or "").lower()


def parse_clarify(text: str) -> tuple[str, str]:
    assistant = ""
    user = ""
    current = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("assistant:"):
            current = "assistant"
            assistant = stripped.split(":", 1)[1].strip()
            continue
        if stripped.lower().startswith("user:"):
            current = "user"
            user = stripped.split(":", 1)[1].strip()
            continue
        if current == "assistant" and stripped:
            assistant = (assistant + " " + stripped).strip()
        elif current == "user" and stripped:
            user = (user + " " + stripped).strip()
    return assistant, user


def promote_main_question(stmts: list[dict]) -> list[dict]:
    """Prefer an interrogative as the main question; demote declarative 'questions'."""
    out = [dict(item) for item in stmts]
    cand = [i for i, item in enumerate(out) if item.get("type") in {"question", "subquestion"}]
    marked = [i for i in cand if "?" in (out[i].get("text") or "")]
    if not cand:
        return out
    main_i = (marked or cand)[-1]
    for i in cand:
        if i == main_i:
            out[i]["type"] = "question"
        elif out[i]["type"] == "question" and "?" not in (out[i].get("text") or ""):
            out[i]["type"] = "background"
        else:
            out[i]["type"] = "subquestion"
    return out


def sentence_count(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?]+", text or "") if p.strip()]
    return len(parts)
