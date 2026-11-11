"""Parse helpers for Synthetic Mixed Training LLM outputs."""

from __future__ import annotations

import re

_QA_PAIR_RE = re.compile(
    r"Question:\s*(.*?)\s*Answer:\s*(.*?)(?=(?:\n\s*Question:)|$)",
    re.IGNORECASE | re.DOTALL,
)
_STRATEGY_SPLIT_RE = re.compile(r"(?:^|\n)\s*##\s+")


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def parse_qa_pairs(text: str) -> list[dict[str, str]]:
    cleaned = strip_code_fences(text)
    pairs: list[dict[str, str]] = []
    for match in _QA_PAIR_RE.finditer(cleaned):
        question = match.group(1).strip()
        answer = match.group(2).strip()
        if question and answer:
            pairs.append({"question": question, "draft_answer": answer})
    return pairs


def parse_strategies(text: str, *, max_strategies: int) -> list[str]:
    cleaned = strip_code_fences(text)
    if "##" in cleaned:
        parts = _STRATEGY_SPLIT_RE.split(cleaned)
        strategies: list[str] = []
        starts_with_heading = cleaned.lstrip().startswith("##")
        for index, part in enumerate(parts):
            piece = part.strip()
            if not piece:
                continue
            if index == 0 and not starts_with_heading:
                continue
            strategies.append(piece)
            if len(strategies) >= max_strategies:
                break
        return strategies
    if cleaned:
        return [cleaned][:max_strategies]
    return []


def parse_nonempty_generation(text: str) -> str:
    cleaned = strip_code_fences(text)
    if not cleaned:
        raise ValueError("Empty generation")
    return cleaned
