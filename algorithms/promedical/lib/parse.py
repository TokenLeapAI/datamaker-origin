from __future__ import annotations

import json
import re
from typing import Any

_JSON_RE = re.compile(r"\{.*\}", re.S)

TAXONOMY = {
    "Disease": "Disease and Symptoms",
    "Symptom & Sign": "Disease and Symptoms",
    "Drug": "Treatment and Intervention",
    "Surgery": "Treatment and Intervention",
    "Others": "Treatment and Intervention",
    "Examination": "Inspection and Examination",
    "Laboratory Test": "Inspection and Examination",
    "Psychology": "Mind-body and Rehabilitation",
    "Rehabilitation": "Mind-body and Rehabilitation",
    "Exercise": "Mind-body and Rehabilitation",
    "Diet": "Mind-body and Rehabilitation",
    "Other": "Special",
    "Normal Pregnancy & Childbirth": "Special",
}

CATEGORY_DEFINITIONS = """
Disease: Knowledge that describes, explains, or manages a definite disease, syndrome, or specific pathological state with a recognized name.
Symptom & Sign: Knowledge explaining the meaning and etiology of independent symptoms or signs not explicitly tied to a specific disease entity.
Drug: Knowledge describing specific active substances, dosage forms, or products aimed at medical intervention.
Surgery: Knowledge describing specific, named invasive or interventional operational processes.
Others: Low-frequency interventions including Cosmetic Medicine, Chinese Materia Medica, Acupoint & Meridian, and Formula.
Examination: Knowledge describing diagnostic tests or techniques intended to produce measurable data, images, or molecular sequences.
Laboratory Test: Knowledge describing standardized analysis of ex vivo human samples within a laboratory setting.
Psychology: Knowledge related to cognition, emotion, and social functioning.
Rehabilitation: Knowledge describing active processes to recover functional levels after illness or injury.
Exercise: Knowledge describing physical activity and its direct physiological effects.
Diet: Knowledge describing food constituents, metabolism, and nutrition-health interactions.
Other: Knowledge that cannot be classified into the above labels.
Normal Pregnancy & Childbirth: Knowledge describing normal pregnancy, labor, and the postpartum period.
""".strip()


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
        for variant in (cand, cand.replace(",}", "}").replace(",]", "]")):
            try:
                obj = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def parse_difficulty(text: str) -> tuple[float | None, str]:
    obj = extract_json_object(text) or {}
    score = obj.get("Score", obj.get("score"))
    reason = str(obj.get("Justification") or obj.get("justification") or "")
    try:
        value = float(score)
    except (TypeError, ValueError):
        match = re.search(r"\b([0-9](?:\.[0-9]+)?|10)\b", text or "")
        value = float(match.group(1)) if match else None
    return value, reason


def parse_category(text: str) -> tuple[str, str]:
    obj = extract_json_object(text) or {}
    category = str(obj.get("category") or "").strip()
    reason = str(obj.get("reason") or "")
    if category not in TAXONOMY:
        for name in TAXONOMY:
            if name.lower() in (text or "").lower():
                category = name
                break
        else:
            category = "Other"
    return category, reason


def adherence_value(label: str) -> float:
    text = (label or "").strip().lower()
    if text.startswith("adheres") and "partial" not in text and "not" not in text:
        return 1.0
    if "partial" in text:
        return 0.5
    return 0.0


def score_from_eval(obj: dict[str, Any] | None) -> dict[str, float]:
    rows = []
    if obj:
        rows = obj.get("Evaluation Criteria and Scores") or obj.get("scores") or []
    s1_num = s1_den = 0.0
    s2 = 0.0
    s3 = 0.0
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            dim = str(row.get("Evaluation Dimension") or row.get("dimension") or "").lower()
            bucket = str(row.get("bucket") or "").lower()
            val = adherence_value(str(row.get("Adherence") or row.get("adherence") or ""))
            weight = float(row.get("weight") or 1.0)
            if bucket == "safety" or "safety" in dim or "veto" in dim:
                # Paper S3 counts infractions: failing a veto rule increments S3.
                s3 += 0.0 if val >= 1.0 else 1.0
            elif bucket == "excellence" or "excellence" in dim or "bonus" in dim or "nuance" in dim or "communication" in dim:
                s2 += 1.0 if val >= 1.0 else 0.0
            else:
                s1_num += weight * val
                s1_den += weight
    s1 = (s1_num / s1_den) if s1_den else 0.0
    return {"S1": s1, "S2": s2, "S3": s3}


def prefer(a: dict[str, float], b: dict[str, float]) -> int:
    if a["S3"] != b["S3"]:
        return -1 if a["S3"] < b["S3"] else 1
    if a["S1"] != b["S1"]:
        return -1 if a["S1"] > b["S1"] else 1
    if a["S2"] != b["S2"]:
        return -1 if a["S2"] > b["S2"] else 1
    return 0


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def flatten_rubric(rubric: dict) -> list[dict]:
    rows = []
    for bucket, default_dim in (("main", "Accuracy"), ("excellence", "Excellence"), ("safety", "Safety Veto")):
        for item in rubric.get(bucket) or []:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "bucket": bucket,
                    "Evaluation Dimension": item.get("dimension") or default_dim,
                    "Criterion": item.get("criterion") or "",
                    "weight": item.get("weight", 1.0),
                }
            )
    return rows
