from __future__ import annotations

import re
from typing import Any

GCS_RE = re.compile(r"\bGCS\s*[:=]?\s*(\d{1,2})\b", re.IGNORECASE)


def _val(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none"} else text


def _as_lines(text: str) -> str:
    return "\n".join(line.rstrip() for line in (text or "").splitlines()).strip()


def build_epcr_block(row: dict) -> str:
    vital = _as_lines(_val(row.get("Vital")))
    procedure = _as_lines(_val(row.get("Procedure")))
    timeseries = _as_lines(_val(row.get("Time-series")))
    lines = [
        f"Call Type: {_val(row.get('Call Type'))}",
        f"Chief Complaint: {_val(row.get('Chief Complaint')) or '-'}",
        "Vital:",
        vital if vital else "-",
        f"Pain: {_val(row.get('Pain')) or '-'}",
        "Procedure:",
        procedure if procedure else "-",
        f"Current Taken Medication: {_val(row.get('Current Taken Medication')) or '-'}",
        f"Medical/Surgical History: {_val(row.get('Medical/Surgical History')) or '-'}",
        f"Allergies: {_val(row.get('Allergies')) or '-'}",
        "Medic Note:",
        _val(row.get("Medic Note")) or "-",
        "Narrative:",
        _val(row.get("Narrative")) or "-",
        f"Protocol: {_val(row.get('Protocols')) or '-'}",
        "Time-series:",
        timeseries if timeseries else "-",
        f"Patient: {_val(row.get('Age'))}, {_val(row.get('Gender'))}",
    ]
    return "\n".join(lines)


def extract_gcs(row: dict, epcr_text: str) -> int:
    if row.get("gcs_total") not in (None, ""):
        try:
            return int(row["gcs_total"])
        except (TypeError, ValueError):
            pass
    match = GCS_RE.search(epcr_text or "")
    if match:
        value = int(match.group(1))
        if 3 <= value <= 15:
            return value
    return 15


def build_topic_flow(gcs: int) -> str:
    if gcs > 8:
        seq = (
            "Introduction → Chief Complaint → Responsiveness Exam → "
            "(History of Present Illness, Pain Assessment) → Primary Assessment → Secondary Assessment → "
            "Exit to Protocol → (Repeated: Reassessments → Take Interventions) → "
            "Transport → Handoff"
        )
        branch = "conscious"
    else:
        seq = (
            "Introduction → Chief Complaint → Responsiveness Exam → "
            "Primary Assessment → Secondary Assessment → (History of Present Illness, Pain Assessment) → "
            "Exit to Protocol → (Repeated: Reassessments → Take Interventions) → "
            "Transport → Handoff"
        )
        branch = "coma"
    notes = (
        'Co-occur: "Take Vital Signs" and "Take Interventions" may occur during '
        "Primary/Secondary/History of Present Illness; repeat vitals after any intervention and later "
        "for trending."
    )
    text = f"**Topic Flow**: {seq}.\n**Notes**: {notes}"
    return branch, text


def _clean(text: str) -> str:
    return " ".join((text or "").strip().split())


def _split_vital_timestamp(line: str) -> tuple[str | None, str]:
    markers = ["pulse-", "resp-", "bp-", "glucose-", "spo2-", "ekg-"]
    idxs = [line.find(":" + marker) for marker in markers if line.find(":" + marker) != -1]
    if not idxs:
        return None, line
    cut = min(idxs)
    return line[:cut], line[cut + 1 :]


def _parse_vital_item(bullet_line: str) -> list[str]:
    line = bullet_line.lstrip("-").strip()
    _, rest = _split_vital_timestamp(line)
    rest = rest.strip()
    if not rest:
        return []
    parts = rest.split()
    out: list[str] = []
    i = 0
    while i < len(parts):
        word = parts[i]
        if word.startswith(("pulse-", "resp-", "bp-", "glucose-", "spo2-")):
            out.append(word)
            i += 1
            continue
        if word.startswith("ekg-"):
            tail = " ".join(parts[i:]).strip()
            if tail:
                out.append(tail)
            break
        tail = " ".join(parts[i:]).strip()
        if tail:
            out.append(tail)
        break
    return out


def _parse_procedure_item(bullet_line: str) -> str:
    line = bullet_line.lstrip("-").strip()
    time_match = re.match(r"^(\d{1,2}:\d{2})\s+(.+)$", line)
    if time_match:
        return time_match.group(2).strip()
    parts = line.split(":", 3)
    if len(parts) == 4:
        return parts[3].strip()
    if ":" in line:
        left, right = line.split(":", 1)
        if left.strip().isdigit() or re.fullmatch(r"\d{1,2}", left.strip()):
            # Avoid splitting clock times such as 12:10 into a leftover minute.
            rest = re.sub(r"^\d{2}\s+", "", right.strip())
            return rest or right.strip()
        return right.strip()
    return line


def parse_structured_concepts(epcr_text: str, include_long_text: bool = True) -> list[str]:
    concepts: list[str] = []
    cur_field = ""
    for raw in (epcr_text or "").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("-"):
            item = stripped[1:].strip()
            if cur_field.lower().startswith("vital"):
                concepts.extend(_parse_vital_item(stripped))
            elif cur_field.lower().startswith("procedure"):
                proc = _parse_procedure_item(stripped)
                if proc and proc != "-":
                    concepts.append(proc)
            elif item:
                concepts.append(item)
            continue
        colon = stripped.find(":")
        if colon != -1 and colon < 40:
            field = stripped[:colon].strip()
            val = _clean(stripped[colon + 1 :])
            cur_field = field
            lower = field.lower()
            if lower.startswith("call type") and val and val != "-":
                concepts.append("Call Type: " + val)
            elif lower.startswith("chief complaint") and val and val != "-":
                concepts.append("Chief Complaint: " + val)
            elif lower.startswith("pain") and val and val != "-":
                concepts.append("Pain: " + val)
            elif lower.startswith("medical/surgical history") and val and val != "-":
                concepts.append("Medical/Surgical History: " + val)
            elif lower.startswith("allergies") and val and val != "-":
                concepts.append("Allergies: " + val)
            elif lower.startswith("current taken medication") and val and val != "-":
                concepts.append("Current Medications: " + val)
            elif lower.startswith("protocol") and val and val != "-":
                concepts.append("Protocol: " + val)
            continue
        if include_long_text and cur_field and (
            cur_field.lower().startswith("medic note") or cur_field.lower().startswith("narrative")
        ):
            cont = _clean(stripped)
            if cont:
                concepts.append(cur_field + ": " + cont)
    out: list[str] = []
    seen: set[str] = set()
    for concept in concepts:
        concept = _clean(concept)
        key = concept.lower()
        if concept and key not in seen:
            seen.add(key)
            out.append(concept)
    return out


NER_PROMPT_EXAMPLES = {
    "gelastic epilepsy",
    "visual seizure",
    "pallor",
    "pale color",
    "aox4",
}


def ground_ner_concepts(ner_concepts: list[str], source_text: str) -> list[str]:
    """Drop NER strings that are only prompt examples and never appear in the ePCR."""
    source = (source_text or "").lower()
    kept = []
    for concept in ner_concepts or []:
        text = _clean(str(concept))
        key = text.lower()
        if not text:
            continue
        if key in NER_PROMPT_EXAMPLES and key not in source:
            continue
        words = [w for w in re.findall(r"[A-Za-z0-9]+", key) if len(w) >= 4]
        if words and not any(word in source for word in words) and key not in source:
            continue
        kept.append(text)
    return kept


def merge_concepts(*groups: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for concept in group or []:
            text = _clean(str(concept))
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                out.append(text)
    return out
