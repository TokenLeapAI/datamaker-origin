from __future__ import annotations

import ast
import re


TASKS = {
    "Role Playing": "Engage in simulated conversations or behaviors by assuming different roles to explore various perspectives or scenarios.",
    "Daily Chat": "Participate in casual conversations, including greetings, small talk, and sharing everyday experiences.",
    "Domain QA": "Provide specialized and accurate answers to questions within a specific domain or field.",
    "Given Material Processing": "Analyze, process, and summarize given texts, data, or other materials.",
    "Response Format Control": "Adjust the format, style, and expression of responses according to specified requirements.",
    "View": "Offer personal opinions, insights, or perspectives on a particular topic.",
    "Creation": "Generate new content such as articles, stories, poetry, designs, etc.",
}


def parse_list(raw: str) -> list[str]:
    match = re.search(r"\[.*\]", raw, re.S)
    blob = match.group(0) if match else raw
    try:
        value = ast.literal_eval(blob)
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
    except Exception:
        pass
    items = re.findall(r'"([^"]+)"|\'([^\']+)\'', raw)
    out = [a or b for a, b in items]
    if out:
        return out
    return [line.strip("-* ").strip() for line in raw.splitlines() if line.strip()][:6]


def parse_questions(raw: str) -> list[dict]:
    rows = []
    for difficulty in ("Easy", "Medium", "Hard"):
        match = re.search(
            rf"\[{difficulty}\]\s*\[Question Start\](.*?)\[Question End\]",
            raw,
            re.I | re.S,
        )
        if match:
            rows.append({"difficulty": difficulty, "question": match.group(1).strip()})
    if len(rows) == 3:
        return rows
    chunks = [part.strip() for part in re.split(r"\n{2,}", raw) if part.strip()]
    fallback = []
    for difficulty, chunk in zip(("Easy", "Medium", "Hard"), chunks[:3]):
        fallback.append({"difficulty": difficulty, "question": chunk})
    return fallback


def parse_between(raw: str, start: str, end: str) -> str:
    match = re.search(re.escape(start) + r"(.*?)" + re.escape(end), raw, re.I | re.S)
    if match:
        return match.group(1).strip()
    return raw.strip()
