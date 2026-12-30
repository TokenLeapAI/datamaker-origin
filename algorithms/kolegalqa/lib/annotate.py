from __future__ import annotations

import re

STATUTE_RE = re.compile(
    r"(?:<LAW>)?([가-힣A-Za-z0-9·\s]{1,40}?(?:법|법률|규정|규칙|시행령|시행규칙|Code|Act|Regulations))(?:</LAW>)?"
    r"\s*(?:제\s*)?(\d+)\s*조(?:\s*제?\s*(\d+)\s*항)?"
)


def extract_statutes(text: str) -> list[dict]:
    found = []
    seen = set()
    for law, article, paragraph in STATUTE_RE.findall(text or ""):
        item = {
            "law": " ".join(law.split()),
            "article": article,
            "paragraph": paragraph or "",
        }
        key = (item["law"], item["article"], item["paragraph"])
        if key in seen:
            continue
        seen.add(key)
        found.append(item)
    return found


def clause_summaries(answer: str, statutes: list[dict]) -> list[dict]:
    sentences = [s.strip() for s in re.split(r"(?<=[.다요])\s+", answer or "") if s.strip()]
    summaries = []
    for statute in statutes:
        needle = f"{statute['article']}조"
        hits = [sent for sent in sentences if needle in sent or statute["law"] in sent]
        summary = hits[0] if hits else ""
        summaries.append({**statute, "summary": summary})
    return summaries


def format_prompt(question: str, category: str) -> str:
    return f"### 질문:\n{question} [분야: {category}]\n\n### 답변:\n"
