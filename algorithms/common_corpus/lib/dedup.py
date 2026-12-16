"""Deduplication by PDF metadata hash or normalized text hash (paper §5)."""

from __future__ import annotations

import hashlib
import re


def normalize_for_hash(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed


def document_dedup_key(doc: dict) -> str:
    pdf_hash = doc.get("pdf_hash")
    if isinstance(pdf_hash, str) and pdf_hash.strip():
        return f"pdf:{pdf_hash.strip()}"
    digest = hashlib.sha256(normalize_for_hash(str(doc.get("text", ""))).encode("utf-8"))
    return f"text:{digest.hexdigest()}"


def deduplicate(docs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep first occurrence; return (kept, rejected_duplicates)."""
    kept: list[dict] = []
    rejects: list[dict] = []
    seen: dict[str, str] = {}
    for doc in docs:
        key = document_dedup_key(doc)
        if key in seen:
            rejects.append(
                {
                    "id": doc["id"],
                    "stage": "dedup",
                    "reason": f"duplicate_of:{seen[key]}",
                    "dedup_key": key,
                }
            )
            continue
        seen[key] = doc["id"]
        updated = dict(doc)
        updated["dedup_key"] = key
        kept.append(updated)
    return kept, rejects
