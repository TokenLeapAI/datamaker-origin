from __future__ import annotations

import json
import re
from pathlib import Path


WORD = re.compile(r"[A-Za-z0-9]+")


def load_topic_rules(path: Path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k).strip(): [str(v).strip() for v in vals] for k, vals in raw.items()}


def criticize_topic_flow(items: list, rules: dict[str, list[str]], allowed_starts=("Introduction", "Dispatch")) -> tuple[bool, str]:
    topic_set = set(rules)
    topics = []
    for item in items or []:
        if isinstance(item, str):
            topics.append(item.strip())
        elif isinstance(item, dict) and item.get("topic"):
            topics.append(str(item["topic"]).strip())
    if not topics:
        return False, "No topics found."
    issues = []
    unknown = [(i, t) for i, t in enumerate(topics) if t not in topic_set]
    if unknown:
        pos = ", ".join(f"{t!r}@{i}" for i, t in unknown)
        issues.append(f"Unknown topic(s) not in topic list: {pos}.")
    if topics[0] not in allowed_starts:
        issues.append(f"Start topic is '{topics[0]}' (allowed: {list(allowed_starts)}).")
    for i in range(len(topics) - 1):
        cur, nxt = topics[i], topics[i + 1]
        if cur not in topic_set or nxt not in topic_set:
            continue
        allowed = rules.get(cur, [])
        if nxt not in allowed:
            preview = ", ".join(allowed[:6])
            issues.append(f"Illegal transition {i}->{i+1}: '{cur}' → '{nxt}'. Allowed next: [{preview}]")
    if issues:
        return False, "Topic flow issues:\n- " + "\n- ".join(issues)
    return True, "Topic flow satisfies the rules."


def _norm(text: str) -> str:
    text = (text or "").strip().lower().replace("-", " ").replace("/", " ")
    text = " ".join(text.split())
    return " ".join(WORD.findall(text))


def in_set_like(concept: str, pool: set[str]) -> bool:
    if not concept:
        return False
    if concept in pool:
        return True
    for other in pool:
        if concept in other or other in concept:
            return True
    return False


def syntactic_concept_diff(source_concepts: list[str], generated_concepts: list[str]) -> tuple[list[str], list[str]]:
    src_norm = [_norm(x) for x in source_concepts if str(x).strip()]
    gen_norm = [_norm(x) for x in generated_concepts if str(x).strip()]
    src_set = {x for x in src_norm if x}
    gen_set = {x for x in gen_norm if x}
    hallucinated = sorted({c for c in gen_set if not in_set_like(c, src_set)})
    missing = sorted({c for c in src_set if not in_set_like(c, gen_set)})
    return missing, hallucinated


CONSCIOUS_RANK = {
    "Dispatch": 0,
    "Introduction": 1,
    "Chief Complaint": 2,
    "Responsiveness Exam": 3,
    "History of Present Illness": 4,
    "Pain Assessment": 5,
    "Primary Assessment": 6,
    "Secondary Assessment": 7,
    "Exit to Protocol": 8,
    "Reassessments": 9,
    "Transport": 10,
    "Handoff": 11,
}
COMA_RANK = {
    "Dispatch": 0,
    "Introduction": 1,
    "Chief Complaint": 2,
    "Responsiveness Exam": 3,
    "Primary Assessment": 4,
    "Secondary Assessment": 5,
    "History of Present Illness": 6,
    "Pain Assessment": 7,
    "Exit to Protocol": 8,
    "Reassessments": 9,
    "Transport": 10,
    "Handoff": 11,
}


def required_topics(gcs: int) -> list[str]:
    if gcs > 8:
        return [
            "Introduction",
            "Chief Complaint",
            "Responsiveness Exam",
            "History of Present Illness",
            "Pain Assessment",
            "Primary Assessment",
            "Secondary Assessment",
            "Exit to Protocol",
            "Reassessments",
            "Transport",
            "Handoff",
        ]
    return [
        "Introduction",
        "Chief Complaint",
        "Responsiveness Exam",
        "Primary Assessment",
        "Secondary Assessment",
        "History of Present Illness",
        "Pain Assessment",
        "Exit to Protocol",
        "Reassessments",
        "Transport",
        "Handoff",
    ]


def ensure_required_topics(items: list[dict], gcs: int, *, dialogue: bool = False) -> list[dict]:
    present = {str(item.get("topic") or "").strip() for item in items or []}
    out = list(items or [])
    for topic in required_topics(gcs):
        if topic in present:
            continue
        if dialogue:
            out.append(
                {
                    "topic": topic,
                    "micro_intent": topic.lower().replace(" ", "_"),
                    "role": "EMT",
                    "utterance": f"We will complete the {topic.lower()} step now.",
                }
            )
        else:
            out.append(
                {
                    "topic": topic,
                    "micro_intent": topic.lower().replace(" ", "_"),
                    "speaker": "Medic",
                    "evidence": [],
                }
            )
        present.add(topic)
    return repair_topic_order(out, gcs)


def repair_topic_order(items: list[dict], gcs: int) -> list[dict]:
    """Stable-sort plan or dialogue items into the GCS topic-flow branch."""
    ranks = CONSCIOUS_RANK if gcs > 8 else COMA_RANK
    keyed = []
    last_assess = 3.0
    for idx, item in enumerate(items or []):
        topic = str(item.get("topic") or "").strip()
        if topic in {"Take Vital Signs", "Take Interventions"}:
            rank = last_assess + 0.1
        else:
            rank = float(ranks.get(topic, 50))
            if topic in {
                "Responsiveness Exam",
                "Primary Assessment",
                "Secondary Assessment",
                "History of Present Illness",
                "Pain Assessment",
                "Exit to Protocol",
                "Reassessments",
            }:
                last_assess = rank
        keyed.append((rank, idx, item))
    keyed.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in keyed]


def format_concept_critique(missing: list[str], hallucinated: list[str]) -> tuple[bool, str]:
    parts = []
    if missing:
        parts.append("Missing concepts (present in ground truth but not covered):\n" + "".join(f"  - {x}\n" for x in missing[:25]))
    if hallucinated:
        parts.append("Hallucinated concepts (asserted but not supported by GT/ePCR):\n" + "".join(f"  - {x}\n" for x in hallucinated[:25]))
    if missing or hallucinated:
        parts.append(
            "Revision Hints:\n"
            "  - Add steps/evidence for missing items.\n"
            "  - Remove or justify unsupported items with citations to ePCR."
        )
        return False, "\n".join(parts).rstrip()
    return True, "No issues."
