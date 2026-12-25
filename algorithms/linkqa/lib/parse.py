from __future__ import annotations

import json
import re
from typing import Any


DIFFICULTY_MAP = {
    "basic": "H1",
    "standard": "H2",
    "improvement": "H3",
    "challenge": "H4",
    "extreme": "H5",
    "other": "H0",
}


def _strip_think(text: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I)
    text = re.sub(r"<\|?think\|?>[\s\S]*?<\|?/think\|?>", "", text, flags=re.I)
    return text.strip()


def _try_load(snippet: str) -> Any:
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        repaired = snippet.replace("\\\\", "<<<DOUBLE_BACKSLASH>>>")
        repaired = repaired.replace("\\", "\\\\")
        repaired = repaired.replace("<<<DOUBLE_BACKSLASH>>>", "\\\\")
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return None


def _recover_objects(blob: str) -> list[dict]:
    objs = []
    i = 0
    while True:
        start = blob.find("{", i)
        if start == -1:
            break
        depth = 0
        in_str = False
        esc = False
        end = None
        for j in range(start, len(blob)):
            ch = blob[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            break
        item = _try_load(blob[start : end + 1])
        if isinstance(item, dict) and item.get("question"):
            objs.append(item)
        i = end + 1
    return objs


def extract_json(text: str) -> Any:
    if not text:
        return None
    cleaned = _strip_think(text)
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.I)
    candidates = [c.strip() for c in fenced] + [cleaned, text.strip()]
    for blob in candidates:
        for opener, closer in (("[", "]"), ("{", "}")):
            start = blob.find(opener)
            end = blob.rfind(closer)
            if start == -1 or end <= start:
                continue
            loaded = _try_load(blob[start : end + 1])
            if loaded is not None:
                return loaded
        recovered = _recover_objects(blob)
        if recovered:
            return recovered
    return None


def parse_kp_list(text: str) -> list[str]:
    data = extract_json(text)
    raw = []
    if isinstance(data, dict):
        raw = data.get("Knowledge Point List") or data.get("knowledge_points") or []
    elif isinstance(data, list):
        raw = data
    out = []
    seen = set()
    for item in raw:
        name = str(item).strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            out.append(name)
    return out[:3]


def parse_discipline(text: str) -> tuple[str, str]:
    data = extract_json(text)
    if isinstance(data, dict):
        primary = str(data.get("primary_discipline") or "").strip() or "Mathematics"
        secondary = str(data.get("secondary_discipline") or "General").strip()
        if primary.lower() == "invalid":
            return "Other", "General"
        return primary, secondary
    return "Mathematics", "General"


def parse_difficulty(text: str) -> str:
    data = extract_json(text)
    tag = ""
    if isinstance(data, dict):
        tag = str(data.get("difficulty_tier") or "").strip().lower()
    if tag not in DIFFICULTY_MAP:
        low = text.lower()
        for name in DIFFICULTY_MAP:
            if name in low:
                tag = name
                break
    return DIFFICULTY_MAP.get(tag, "H3")


def parse_canonical_kp(text: str, fallback: str) -> str:
    data = extract_json(text)
    if isinstance(data, dict):
        name = str(data.get("canonical") or data.get("knowledge_point") or "").strip()
        if name:
            return name
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    return line or fallback


def contains_invalid_patterns(text: str) -> bool:
    if "    pass" in text:
        return True
    if text.lower().endswith("answer:"):
        return True
    if re.search(r"Answer[:\s\f\n\r\t\v]*$", text):
        return True
    return False


def has_repetition(text: str) -> bool:
    tokens = text.split()[-100:]
    for n in range(5, 16):
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        for idx, gram in enumerate(ngrams):
            count = 0
            for nxt in range(idx + n, len(ngrams), n):
                if gram == ngrams[nxt]:
                    count += 1
            if count > 5:
                return True
    return False


def ngrams(text: str, n: int = 10) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+", text.lower())
    return {tuple(tokens[i : i + n]) for i in range(0, max(0, len(tokens) - n + 1))}


def parse_markdown_questions(text: str) -> list[dict]:
    """Stand-in parser when the generator ignores the JSON schema."""
    blocks = re.split(r"(?i)(?:^|\n)#{0,3}\s*Question\s*\d+\s*[:.\-]*", text)
    out = []
    for block in blocks[1:]:
        q_match = re.search(
            r"(?is)(?:\*\*Question:\*\*|Question:|\*\*Prompt:\*\*|Prompt:)?\s*(.+?)(?=\n\s*(?:\*\*)?(?:Solution|Answer|Final Answer))",
            block,
        )
        if not q_match:
            q_match = re.search(r"(?is)^\s*(.+?)(?=\n\s*(?:\*\*)?(?:Solution|Answer))", block)
        if not q_match:
            continue
        question = re.sub(r"\*+", "", q_match.group(1)).strip()
        sol_match = re.search(r"(?is)(?:\*\*)?Solution(?: Steps)?:(?:\*\*)?\s*(.+?)(?=\n\s*(?:\*\*)?(?:Final Answer|Answer)\s*:|\Z)", block)
        ans_match = re.search(r"(?is)(?:\*\*)?(?:Final Answer|Answer)\s*:(?:\*\*)?\s*(.+?)(?=\n#{0,3}\s*Question|\Z)", block)
        solution = sol_match.group(1).strip() if sol_match else ""
        final = ans_match.group(1).strip() if ans_match else ""
        if not final and solution:
            tail = re.split(r"(?i)final answer[:\s]*", solution)
            final = tail[-1].strip() if len(tail) > 1 else solution.strip().splitlines()[-1]
        if question and final:
            out.append({"question": question, "solution": solution, "final_answer": final[:800]})
    return out


def token_cosine(a: str, b: str) -> float:
    ta = re.findall(r"\w+", a.lower())
    tb = re.findall(r"\w+", b.lower())
    if not ta or not tb:
        return 0.0
    va: dict[str, int] = {}
    vb: dict[str, int] = {}
    for t in ta:
        va[t] = va.get(t, 0) + 1
    for t in tb:
        vb[t] = vb.get(t, 0) + 1
    keys = set(va) | set(vb)
    dot = sum(va.get(k, 0) * vb.get(k, 0) for k in keys)
    na = sum(v * v for v in va.values()) ** 0.5
    nb = sum(v * v for v in vb.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
