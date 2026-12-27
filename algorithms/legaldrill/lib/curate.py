from __future__ import annotations

import re

from lib.parse import jaccard, tokenize

STOPWORDS = {
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "for", "by", "with", "is", "are",
    "does", "do", "did", "this", "that", "these", "those", "my", "your", "his", "her", "its",
    "be", "as", "at", "from", "it", "if", "any", "not", "no", "yes", "document", "allow",
    "perform", "question", "practice", "description", "clause", "policy",
}


ERROR_TAXONOMY = [
    "Missing condition",
    "Logical leap",
    "Statutory/clause misinterpretation",
    "Hallucination",
    "Overgeneralization",
    "Ignoring exceptions",
]


def normalize_yes_no(value: str) -> str:
    text = (value or "").strip().lower()
    if text in {"yes", "y", "true", "entailment", "entailed"}:
        return "Yes"
    if text in {"no", "n", "false", "contradiction", "not entailed"}:
        return "No"
    return (value or "").strip()


def split_snippets(document: str) -> list[str]:
    chunks = [part.strip() for part in re.split(r"\n\s*\n+", document or "") if part.strip()]
    if len(chunks) <= 1:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", document or "") if s.strip()]
        chunks = []
        buf = []
        for sent in sentences:
            buf.append(sent)
            if len(buf) >= 3:
                chunks.append(" ".join(buf))
                buf = []
        if buf:
            chunks.append(" ".join(buf))
    return chunks


def content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 2}


def retrieve_snippets(question: str, document: str, top_k: int) -> list[dict]:
    q_tokens = content_tokens(question)
    scored = []
    for idx, snippet in enumerate(split_snippets(document), start=1):
        overlap = len(q_tokens & content_tokens(snippet))
        scored.append({"id": f"snip-{idx}", "text": snippet, "score": overlap})
    scored.sort(key=lambda row: (-row["score"], row["id"]))
    kept = [row for row in scored[: max(1, top_k)] if row["text"]]
    return kept or [{"id": "snip-1", "text": (document or "")[:1200], "score": 0}]


def preprocess_item(item: dict, top_k: int) -> dict | None:
    question = str(item.get("question") or "").strip()
    gold = normalize_yes_no(str(item.get("ground_truth") or item.get("answer") or ""))
    if not question or gold not in {"Yes", "No"}:
        return None
    contract = str(item.get("contract") or item.get("context") or "").strip()
    document = str(item.get("document") or "").strip()
    snippets = item.get("snippets") if isinstance(item.get("snippets"), list) else []
    retrieved = []
    if not contract and document:
        retrieved = retrieve_snippets(question, document, top_k)
        contract = "\n\n".join(row["text"] for row in retrieved)
    elif snippets:
        retrieved = [{"id": f"snip-{i}", "text": str(s), "score": 1} for i, s in enumerate(snippets, start=1)]
        if not contract:
            contract = "\n\n".join(str(s) for s in snippets[:top_k])
    if not contract:
        return None
    return {
        "id": str(item.get("id") or ""),
        "task": str(item.get("task") or "legal_qa"),
        "contract": contract,
        "question": question,
        "ground_truth": gold,
        "retrieved_snippets": retrieved,
        "source_has_document": bool(document),
    }


def context_agnostic_ok(instruction: str, contract: str, question: str) -> bool:
    inst = (instruction or "").strip()
    if len(inst) < 24:
        return False
    source_tokens = tokenize(contract) | tokenize(question)
    rare = {tok for tok in tokenize(inst) if len(tok) >= 8 and tok in source_tokens}
    return len(rare) <= 2


def dedup_bank(rows: list[dict], threshold: float = 0.85) -> list[dict]:
    kept: list[dict] = []
    for row in rows:
        inst = str(row.get("reproduction_instruction") or "")
        if any(jaccard(inst, str(prev.get("reproduction_instruction") or "")) >= threshold for prev in kept):
            continue
        kept.append(row)
    return kept
