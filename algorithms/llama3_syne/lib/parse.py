from __future__ import annotations

import re


def token_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text))


def parse_qa(raw: str) -> tuple[str, str]:
    problem = ""
    solution = ""
    m_p = re.search(r"\[Problem\]\s*(.*?)(?=\[Solution\]|$)", raw, re.S | re.I)
    m_s = re.search(r"\[Solution\]\s*(.*)$", raw, re.S | re.I)
    if m_p:
        problem = m_p.group(1).strip()
    if m_s:
        solution = m_s.group(1).strip()
    if not problem:
        problem = raw.strip()
    return problem, solution


def parse_topic(raw: str, allowed: list[str]) -> str:
    lowered = raw.lower()
    for topic in allowed:
        if topic.lower() in lowered:
            return topic
    return allowed[0] if allowed else "general"
