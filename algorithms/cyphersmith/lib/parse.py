from __future__ import annotations

import json
import re
from typing import Any


ONTOLOGY_FORMATS = [
    "Class List: A flat list of classes, value properties, and relationships.",
    "Structured YAML: A structured format with inheritance, data types, property cardinality, and relationships expressed as properties.",
    'Python Dict: Node types, property schemas, and relationship patterns using nested dictionaries.',
    "Neo4j Constraints: Node labels, property types, and relationship patterns in Neo4j Cypher.",
]

COMPLEXITY_LEVELS = [
    "1. Single Node – Basic Filter: Query a single class with simple filtering or projection.",
    "2. Single Node – Sorting, Aggregation, or Complex Filtering: Query a single class and apply ordering, limiting, simple aggregation, or advanced value filters.",
    "3. Two-Node Traversal – Basic Join: Query two related classes via a single relationship.",
    "4. Multi-Hop Traversal – Chain of Joins: Traverse paths across 3 or more node types via multiple relationships.",
    "5. Aggregation Across Relationships: Traverse and aggregate over related nodes or relationships.",
    "6. Optional Patterns and Conditional Logic: Handle incomplete or alternative data using optional matches or logic.",
    "7. Subqueries and Nested Reasoning: Use subqueries to compute intermediate values or nested logic.",
    "8. Structural, Path-Based, or Temporal Reasoning: Perform reasoning over graph structure, paths, or time.",
]

QUESTION_TYPES = [
    "1. Direct Question: Phrase the question as a direct question, such as 'Who...', 'What...', 'Which...'.",
    "2. Imperative Command: Phrase the question as a command or instruction, such as 'List...', 'Find...', 'Show me...'.",
    "3. Elliptical Query: Use a short, fragment-style query omitting auxiliary verbs or subjects (e.g., 'Players on team').",
    "4. Descriptive Goal: Express the user's goal or intent in natural language, such as 'I want to find...' or 'Looking for...'.",
    "5. Filtering Request: Focus the question on filters or constraints, such as 'Only include...', 'Exclude those...', or 'With salary above 50K...'.",
    "6. Comparative Aggregation: Use comparisons or aggregations, such as 'Which team has the most wins?', 'Top 5 players by score'.",
    "7. Yes/No Question: Pose the question as a yes/no inquiry, such as 'Is John a coach?', 'Has the team won a championship?'.",
]

TEMPERATURES = (0.6, 0.7, 0.8, 0.9)

_JSON_RE = re.compile(r"\{.*\}", re.S)


def extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    candidates = [raw]
    match = _JSON_RE.search(raw)
    if match:
        candidates.append(match.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _as_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return None


def parse_generation(text: str) -> dict[str, str] | None:
    obj = extract_json_object(text)
    if not obj:
        return None
    out = {}
    for key in ("ontology", "query", "question", "reasoning"):
        value = _as_text(obj.get(key))
        if not value:
            return None
        out[key] = value
    return out


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+|[:()\[\]{}.,=<>+\-*/]", (text or "").lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = tokenize(pred), tokenize(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    pc, gc = {}, {}
    for tok in p:
        pc[tok] = pc.get(tok, 0) + 1
    for tok in g:
        gc[tok] = gc.get(tok, 0) + 1
    overlap = sum(min(pc.get(k, 0), gc.get(k, 0)) for k in set(pc) | set(gc))
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)
