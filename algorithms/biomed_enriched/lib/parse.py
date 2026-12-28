from __future__ import annotations

import re


def parse_annotation(raw: str) -> dict:
    text = raw or ""
    score = None
    domain = None
    doc_type = None
    explanation = ""
    score_match = re.search(r"Educational score:\s*([1-5](?:\.\d+)?)", text, flags=re.I)
    domain_match = re.search(r"Domain:\s*([A-Za-z ]+)", text, flags=re.I)
    type_match = re.search(r"Document type:\s*([A-Za-z ]+)", text, flags=re.I)
    expl_match = re.search(r"Explanation:\s*(.+)", text, flags=re.I)
    if score_match:
        score = float(score_match.group(1))
    if domain_match:
        domain = domain_match.group(1).strip().splitlines()[0].strip().lower()
    if type_match:
        doc_type = type_match.group(1).strip().splitlines()[0].strip().lower()
    if expl_match:
        explanation = expl_match.group(1).strip()
    domain_map = {"biomedical": "Biomedical", "clinical": "Clinical", "other": "Other"}
    type_map = {
        "clinical case": "Clinical Case",
        "case": "Clinical Case",
        "study": "Study",
        "review": "Review",
        "other": "Other",
    }
    return {
        "educational_score": score,
        "domain": domain_map.get(domain or "", None),
        "document_type": type_map.get(doc_type or "", None),
        "explanation": explanation,
    }
