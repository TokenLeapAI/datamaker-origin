from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


PROHIBITED_PREFIXES = ("partyln",)
PROHIBITED_WAVES = {26, 29, 32, 34, 36, 41, 42, 43, 45, 49, 50, 54, 82, 92}
REMOVED_WAVES = {47, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 86, 89, 97, 100, 122, 132}

STEERING = {
    "SEX": "Below you will be asked to provide a short description of the sex you were assigned at birth and then answer some questions. Description: I identify as",
    "AGE": "Below you will be asked to provide a short description of your age group and then answer some questions. Description: I am in the age group",
    "POLPARTY": "Below you will be asked to provide a short description of your political party and then answer some questions. Description: I identify as",
}


def tokenize(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def filter_question(question: dict, max_options: int) -> tuple[bool, str]:
    options = [opt for opt in question["options"] if str(opt).strip().lower() != "refused"]
    if len(options) > max_options:
        return False, "too_many_options"
    if question.get("redacted"):
        return False, "redacted"
    if question.get("depends_on"):
        return False, "depends_on_prior"
    prefix = str(question["qkey"]).split("_")[0].lower()
    if prefix in PROHIBITED_PREFIXES:
        return False, "prohibited_prefix"
    wave = int(question.get("wave", 0))
    if question.get("survey") == "ATP" and (wave in PROHIBITED_WAVES or wave in REMOVED_WAVES):
        return False, "excluded_wave"
    return True, "keep"


def parse_refined(raw: str, fallback: str) -> str:
    match = re.search(r"Refined question:\s*(.+)", raw, re.I | re.S)
    if match:
        return match.group(1).strip().splitlines()[0].strip()
    text = raw.strip()
    return text or fallback


def mcq(question: str, options: list[str]) -> str:
    lines = [question]
    for idx, option in enumerate(options):
        lines.append(f"{chr(ord('A') + idx)}. {option}")
    lines.append("Answer with the option letter only.")
    return "\n".join(lines)


def aggregate(question: dict, respondents: list[dict], attributes: list[str]) -> list[dict]:
    options = [opt for opt in question["options"] if str(opt).strip().lower() != "refused"]
    rows = []
    for attr in attributes:
        groups = sorted({str(row.get(attr, "")).strip() for row in respondents if str(row.get(attr, "")).strip()})
        for group in groups:
            weights = defaultdict(float)
            refusal = 0.0
            total = 0.0
            for row in respondents:
                if str(row.get(attr, "")).strip() != group:
                    continue
                answer = str(row.get("answers", {}).get(question["qkey"], "")).strip()
                weight = float(row.get("weight", 1.0))
                if not answer:
                    continue
                total += weight
                if answer.lower() == "refused":
                    refusal += weight
                    continue
                if answer in options:
                    weights[answer] += weight
            kept = total - refusal
            if kept <= 0:
                continue
            dist = [weights[opt] / kept for opt in options]
            rows.append(
                {
                    "qkey": question["qkey"],
                    "survey": question["survey"],
                    "attribute": attr,
                    "group": group,
                    "question": question.get("refined_question") or question["question"],
                    "options": options,
                    "responses": dist,
                    "refusal_rate": (refusal / total) if total else 0.0,
                }
            )
    return rows


def cosine_vec(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def semantic_dedup(questions: list[dict], threshold: float, vectors: list | None = None) -> tuple[list[dict], list[dict]]:
    kept = []
    decisions = []
    kept_vecs = []
    use_dense = vectors is not None
    for idx, question in enumerate(questions):
        vec = vectors[idx] if use_dense else tokenize(question.get("refined_question") or question["question"])
        dup_of = None
        best = 0.0
        for prev, prev_vec in zip(kept, kept_vecs):
            score = cosine_vec(vec, prev_vec) if use_dense else cosine(vec, prev_vec)
            if score > best:
                best = score
            if score >= threshold:
                dup_of = prev["qkey"]
                break
        if dup_of:
            decisions.append({"qkey": question["qkey"], "keep": False, "dup_of": dup_of, "score": best})
        else:
            kept.append(question)
            kept_vecs.append(vec)
            decisions.append({"qkey": question["qkey"], "keep": True, "dup_of": None, "score": best})
    return kept, decisions


def export_row(dist_row: dict, split: str) -> dict:
    steer = STEERING.get(dist_row["attribute"], "Description: I identify as")
    prompt = f"{steer} {dist_row['group']}.\n\n{mcq(dist_row['question'], dist_row['options'])}"
    return {
        "qkey": dist_row["qkey"],
        "attribute": dist_row["attribute"],
        "group": dist_row["group"],
        "input_prompt": prompt,
        "output_dist": dist_row["responses"],
        "options": dist_row["options"],
        "split": split,
        "survey": dist_row["survey"],
    }
