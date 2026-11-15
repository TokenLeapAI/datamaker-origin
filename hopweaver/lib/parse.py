"""Parsers for HopWeaver tagged LLM outputs (official non-JSON formats)."""

from __future__ import annotations

import re


def _strip_complete(text: str) -> str:
    return text.replace("<|COMPLETE|>", "").strip()


def _tuple_parts(blob: str) -> list[str]:
    """Split a ("a"<|>"b"<|>"c") style tuple into fields."""
    inner = blob.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    parts = [part.strip().strip('"').strip("'") for part in inner.split("<|>")]
    return parts


def parse_bridge_entity(response: str) -> dict | None:
    text = _strip_complete(response)
    sections = [sec.strip() for sec in text.split(" ## ") if sec.strip()]
    name = ""
    entity_type = ""
    segments: list[str] = []
    query = ""
    for section in sections:
        parts = _tuple_parts(section)
        if not parts:
            continue
        tag = parts[0].strip().lower().strip('"')
        if tag == "bridge_entity" and len(parts) >= 3:
            name = parts[1].strip()
            entity_type = parts[2].strip()
        elif tag == "relevant_segments" and len(parts) >= 3:
            if not name:
                name = parts[1].strip()
            segments.append(parts[2].strip())
        elif tag == "query" and len(parts) >= 3:
            if not name:
                name = parts[1].strip()
            query = parts[2].strip()
    if not name or not entity_type or not segments or not query:
        return None
    return {
        "name": name,
        "type": entity_type,
        "segments": segments,
        "query": query,
    }


def parse_sub_questions(response: str) -> dict | None:
    text = response.strip()
    if "INVALID_BRIDGE_CONNECTION" in text:
        return None
    analysis: dict[str, str] = {
        "bridge_connection": "",
        "doc_a_seg": "",
        "doc_b_seg": "",
        "reasoning_path": "",
    }
    bridge_m = re.search(
        r"Bridge connection:\s*(.+?)(?:\nDocument A segments:|\nSUB-QUESTIONS:|\Z)",
        text,
        flags=re.I | re.S,
    )
    doc_a_m = re.search(
        r"Document A segments:\s*(.+?)(?:\nDocument B segments:|\nSUB-QUESTIONS:|\Z)",
        text,
        flags=re.I | re.S,
    )
    doc_b_m = re.search(
        r"Document B segments:\s*(.+?)(?:\nReasoning path:|\nSUB-QUESTIONS:|\Z)",
        text,
        flags=re.I | re.S,
    )
    reason_m = re.search(
        r"Reasoning path:\s*(.+?)(?:\nSUB-QUESTIONS:|\Z)",
        text,
        flags=re.I | re.S,
    )
    if bridge_m:
        analysis["bridge_connection"] = bridge_m.group(1).strip()
    if doc_a_m:
        analysis["doc_a_seg"] = doc_a_m.group(1).strip()
    if doc_b_m:
        analysis["doc_b_seg"] = doc_b_m.group(1).strip()
    if reason_m:
        analysis["reasoning_path"] = reason_m.group(1).strip()

    sub_questions: list[dict] = []
    for idx in (1, 2):
        q_m = re.search(
            rf"Sub-question\s*{idx}:\s*(.+?)(?:\nAnswer\s*{idx}:|\nSub-question|\Z)",
            text,
            flags=re.I | re.S,
        )
        a_m = re.search(
            rf"Answer\s*{idx}:\s*(.+?)(?:\nSub-question|\nMULTI-HOP|\Z)",
            text,
            flags=re.I | re.S,
        )
        if not q_m or not a_m:
            continue
        sub_questions.append(
            {
                "question": q_m.group(1).strip(),
                "answer": a_m.group(1).strip(),
                "source": "Document A" if idx == 1 else "Document B",
            }
        )
    if len(sub_questions) != 2:
        return None
    if len(analysis["doc_b_seg"].split()) < 20:
        return None
    return {"analysis": analysis, "sub_questions": sub_questions}


def parse_multi_hop(response: str) -> dict | None:
    text = response.strip()
    if re.match(r"^NONE\b", text, flags=re.I):
        return None
    q_m = re.search(
        r"MULTI-HOP QUESTION:\s*(.+?)(?:\nANSWER:|\Z)",
        text,
        flags=re.I | re.S,
    )
    a_m = re.search(
        r"ANSWER:\s*(.+?)(?:\nREASONING PATH:|\Z)",
        text,
        flags=re.I | re.S,
    )
    r_m = re.search(
        r"REASONING PATH:\s*(.+?)(?:\nSOURCES:|\Z)",
        text,
        flags=re.I | re.S,
    )
    s_m = re.search(r"SOURCES:\s*(.+?)\Z", text, flags=re.I | re.S)
    if not q_m or not a_m:
        return None
    return {
        "multi_hop_question": q_m.group(1).strip(),
        "answer": a_m.group(1).strip(),
        "reasoning_path": r_m.group(1).strip() if r_m else "",
        "sources": s_m.group(1).strip() if s_m else "",
    }


def parse_bridge_polish(response: str) -> dict | None:
    text = response.strip()
    upper = text.upper()
    if "[PASS]" in upper:
        return {"status": "PASS"}
    if "[REJECTED]" in upper:
        return {"status": "REJECTED"}
    status = None
    if "[ADJUST]" in upper:
        status = "ADJUST"
    elif "[REWORKED]" in upper:
        status = "REWORKED"
    if status is None:
        return None
    path_m = re.search(
        r"REFINED_REASONING_PATH:\s*(.+?)(?:\nREFINED_QUESTION:|\Z)",
        text,
        flags=re.I | re.S,
    )
    q_m = re.search(
        r"REFINED_QUESTION:\s*(.+?)(?:\nREFINED_ANSWER:|\Z)",
        text,
        flags=re.I | re.S,
    )
    a_m = re.search(r"REFINED_ANSWER:\s*(.+?)\Z", text, flags=re.I | re.S)
    if not path_m or not q_m or not a_m:
        return None
    return {
        "status": status,
        "refined_reasoning_path": path_m.group(1).strip(),
        "refined_question": q_m.group(1).strip(),
        "answer": a_m.group(1).strip(),
    }


def parse_compare_entities(response: str) -> dict | None:
    text = _strip_complete(response)
    sections = [sec.strip() for sec in text.split(" ## ") if sec.strip()]
    subject_name = ""
    subject_type = ""
    attributes: list[dict] = []
    for section in sections:
        parts = _tuple_parts(section)
        if not parts:
            continue
        tag = parts[0].strip().lower().strip('"')
        if tag == "subject_entity" and len(parts) >= 3:
            subject_name = parts[1].strip()
            subject_type = parts[2].strip()
        elif tag == "attribute" and len(parts) >= 3:
            attributes.append(
                {
                    "name": parts[1].strip(),
                    "value": parts[2].strip(),
                }
            )
    if not subject_name or subject_name.lower() == "subject ambiguous":
        return None
    if not subject_type or not attributes:
        return None
    return {
        "subject_entity": {"name": subject_name, "type": subject_type},
        "attributes": attributes,
    }


def parse_compare_filter(response: str) -> dict | None:
    text = _strip_complete(response)
    sections = [sec.strip() for sec in text.split(" ## ") if sec.strip()]
    entity_score: int | None = None
    attribute_scores: list[dict] = []
    for section in sections:
        parts = _tuple_parts(section)
        if not parts:
            continue
        tag = parts[0].strip().lower().strip('"')
        if tag == "entity_score" and len(parts) >= 2:
            try:
                entity_score = int(float(parts[1].strip().strip('"')))
            except ValueError:
                return None
        elif tag == "attribute_score" and len(parts) >= 4:
            try:
                score = int(float(parts[3].strip().strip('"')))
            except ValueError:
                continue
            attribute_scores.append(
                {
                    "name": parts[1].strip(),
                    "value": parts[2].strip(),
                    "comparability_score": score,
                }
            )
    if entity_score is None:
        return None
    return {
        "entity_score": entity_score,
        "attribute_scores": attribute_scores,
    }


def parse_compare_query(response: str) -> dict | None:
    text = _strip_complete(response)
    match = re.search(r"\(([^)]+)\)", text)
    blob = match.group(0) if match else text
    parts = _tuple_parts(blob)
    if not parts:
        return None
    tag = parts[0].strip().lower().strip('"')
    if tag == "recall_focused_verify" and len(parts) >= 4:
        return {
            "query_type": "recall_focused_verify",
            "entity_b_name": parts[1].strip(),
            "attribute_x": parts[2].strip(),
            "verification_query": parts[3].strip(),
        }
    if tag == "search_queries" and len(parts) >= 4:
        return {
            "query_type": "search_queries",
            "search_queries": [parts[1].strip(), parts[2].strip(), parts[3].strip()],
        }
    return None


def parse_compare_question(response: str) -> dict | None:
    text = response.strip()
    if re.match(r"^FAIL\b", text, flags=re.I):
        return None
    if not re.match(r"^PASS\b", text, flags=re.I):
        return None
    fields = {
        "entity_a": "",
        "entity_b": "",
        "attribute_compared": "",
        "multi_hop_question": "",
        "answer": "",
        "fact_entity_a": "",
        "fact_entity_b": "",
        "relevant_paragraph_a": "",
        "relevant_paragraph_b": "",
    }
    for key in fields:
        match = re.search(
            rf"^{key}:\s*(.+)$",
            text,
            flags=re.I | re.M,
        )
        if match:
            fields[key] = match.group(1).strip()
    required = (
        "entity_a",
        "entity_b",
        "attribute_compared",
        "multi_hop_question",
        "answer",
        "fact_entity_a",
        "fact_entity_b",
        "relevant_paragraph_a",
        "relevant_paragraph_b",
    )
    if any(not fields[key] for key in required):
        return None
    return fields


def parse_comparison_polish(response: str) -> dict | None:
    text = response.strip()
    upper = text.upper()
    if "[PASS]" in upper:
        return {"status": "PASS"}
    if "[REJECTED]" in upper:
        reason_m = re.search(r"REASON:\s*(.+?)\Z", text, flags=re.I | re.S)
        return {
            "status": "REJECTED",
            "reason": reason_m.group(1).strip() if reason_m else "",
        }
    status = None
    if "[ADJUST]" in upper:
        status = "ADJUST"
    elif "[REWORKED]" in upper:
        status = "REWORKED"
    if status is None:
        return None
    q_m = re.search(
        r"REFINED_QUESTION:\s*(.+?)(?:\nREFINED_ANSWER:|\Z)",
        text,
        flags=re.I | re.S,
    )
    a_m = re.search(
        r"REFINED_ANSWER:\s*(.+?)(?:\nREFINED_FACT_A:|\Z)",
        text,
        flags=re.I | re.S,
    )
    if not q_m:
        return None
    result: dict = {
        "status": status,
        "refined_question": q_m.group(1).strip(),
    }
    if a_m:
        result["refined_answer"] = a_m.group(1).strip()
    fa = re.search(
        r"REFINED_FACT_A:\s*(.+?)(?:\nREFINED_FACT_B:|\Z)",
        text,
        flags=re.I | re.S,
    )
    fb = re.search(r"REFINED_FACT_B:\s*(.+?)\Z", text, flags=re.I | re.S)
    if fa:
        result["refined_fact_a"] = fa.group(1).strip()
    if fb:
        result["refined_fact_b"] = fb.group(1).strip()
    return result
