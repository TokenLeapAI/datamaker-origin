"""Response parsers for Explorer / Tracker / Actor."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

EXPLORE_SINGLE_RE = re.compile(
    r"```(?:txt)?\s*\[Question\]:\s*(.*?)\s*\[Answer\]:\s*(.*?)\s*"
    r"\[Reasoning Steps\]:\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
EXPLORE_SINGLE_FALLBACK_RE = re.compile(
    r"```(?:txt)?\s*\[Question\]:\s*(.*?)\s*\[Answer\]:\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
EXPLORE_RETRIEVAL_RE = re.compile(r"```(?:txt)?\s*(.*?)```", re.DOTALL)
TRACK_RE = re.compile(
    r"```(?:txt)?\s*\[question\]:\s*(.*?)\s*\[evaluator\]:\s*(.*?)\s*"
    r"\[answer_format\]:\s*(.*?)\s*\[answer\]:\s*(.*?)\s*\[tag\]:\s*(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
ACTION_RE = re.compile(
    r"Action\s*:\s*([A-Za-z_]+)\s*\((.*)\)\s*$",
    re.DOTALL | re.MULTILINE,
)
THOUGHT_RE = re.compile(r"Thought\s*:\s*(.*?)(?=\nAction\s*:|$)", re.DOTALL | re.IGNORECASE)


class ParseError(ValueError):
    pass


def parse_explorer_single(text: str) -> tuple[str, str, list[str]]:
    matched = EXPLORE_SINGLE_RE.findall(text)
    if matched:
        question, answer, reasoning = [part.strip() for part in matched[0]]
        steps = [line.strip() for line in reasoning.splitlines() if line.strip()]
        if not question or not answer:
            raise ParseError("Empty question or answer from explorer")
        return question, answer, steps
    matched = EXPLORE_SINGLE_FALLBACK_RE.findall(text)
    if matched:
        question, answer = [part.strip() for part in matched[0]]
        if not question or not answer:
            raise ParseError("Empty question or answer from explorer")
        return question, answer, []
    raise ParseError("Failed to parse explorer single/comprehensive response")


def parse_explorer_retrieval(text: str) -> str:
    matched = EXPLORE_RETRIEVAL_RE.findall(text)
    if matched:
        question = matched[-1].strip()
        if question:
            return question
    stripped = text.strip()
    if stripped:
        return stripped
    raise ParseError("Failed to parse explorer retrieval response")


def _parse_evaluator_blob(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            obj = json.loads(cleaned.replace("'", '"'))
        except json.JSONDecodeError:
            try:
                obj = ast.literal_eval(cleaned)
            except (SyntaxError, ValueError) as exc:
                raise ParseError(f"Failed to parse evaluator JSON: {cleaned[:200]}") from exc
    if not isinstance(obj, dict):
        raise ParseError("Evaluator must be a JSON object")
    if "eval_func" not in obj or "eval_kwargs" not in obj:
        raise ParseError("Evaluator requires eval_func and eval_kwargs")
    return obj


def parse_tracker(text: str) -> dict[str, Any]:
    matched = TRACK_RE.findall(text)
    if not matched:
        raise ParseError("Failed to parse tracker response")
    question, evaluator_raw, answer_format, answer, tag = [
        part.strip() for part in matched[0]
    ]
    tag_l = tag.lower().strip().strip("`")
    if tag_l not in {"subjective", "objective"}:
        raise ParseError(f"Invalid tracker tag: {tag}")
    if not question or not answer_format or not answer:
        raise ParseError("Tracker returned empty required fields")
    return {
        "question": question,
        "evaluator": _parse_evaluator_blob(evaluator_raw),
        "answer_format": answer_format,
        "answer": answer,
        "tag": tag_l,
    }


def _parse_kwargs(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if not raw:
        return {}
    # Prefer key=value Python-call form: query="...", limit=3
    try:
        fake = f"f({raw})"
        tree = ast.parse(fake, mode="eval")
        if not isinstance(tree.body, ast.Call):
            raise ValueError("not a call")
        kwargs: dict[str, Any] = {}
        for keyword in tree.body.keywords:
            if keyword.arg is None:
                continue
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        if tree.body.args:
            # positional fallback unused
            pass
        if kwargs:
            return kwargs
    except (SyntaxError, ValueError):
        pass
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    raise ParseError(f"Could not parse action kwargs: {raw[:200]}")


def parse_actor_turn(text: str) -> tuple[str, str, dict[str, Any]]:
    thought_match = THOUGHT_RE.search(text)
    thought = thought_match.group(1).strip() if thought_match else ""
    action_match = ACTION_RE.search(text)
    if not action_match:
        raise ParseError("Actor response missing Action: ...")
    action_type = action_match.group(1).strip()
    kwargs = _parse_kwargs(action_match.group(2))
    return thought, action_type, kwargs
