"""Parse LLM outputs for GA pairs, questions, and answers."""

from __future__ import annotations

import json
import random
import re
from typing import Any


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(
    r"<(?:think|thinking|redacted_reasoning)>[\s\S]*?</(?:think|thinking|redacted_reasoning)>",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def extract_json_payload(text: str) -> Any:
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("empty LLM output")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = _FENCE_RE.search(cleaned)
    if match:
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError(f"failed to parse fenced JSON: {exc}") from exc

    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    starts = [s for s in (start_obj, start_arr) if s != -1]
    if not starts:
        raise ValueError("no JSON object/array found in LLM output")
    start = min(starts)
    end_obj = cleaned.rfind("}")
    end_arr = cleaned.rfind("]")
    end = max(end_obj, end_arr)
    if end <= start:
        raise ValueError("incomplete JSON in LLM output")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse JSON slice: {exc}") from exc


def _normalize_ga_pair(raw: Any, *, index: int) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"GA pair {index} is not an object")
    genre = raw.get("genre")
    audience = raw.get("audience")
    if not isinstance(genre, dict) or not isinstance(audience, dict):
        raise ValueError(f"GA pair {index} missing genre/audience objects")
    genre_title = genre.get("title")
    genre_desc = genre.get("description")
    audience_title = audience.get("title")
    audience_desc = audience.get("description")
    fields = (genre_title, genre_desc, audience_title, audience_desc)
    if any(not isinstance(v, str) or not v.strip() for v in fields):
        raise ValueError(f"GA pair {index} missing required title/description fields")
    return {
        "genre_title": genre_title.strip(),
        "genre_description": genre_desc.strip(),
        "audience_title": audience_title.strip(),
        "audience_description": audience_desc.strip(),
    }


def parse_ga_pairs(text: str, *, expected: int) -> list[dict[str, str]]:
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        for key in ("gaPairs", "ga_pairs", "pairs", "results"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise ValueError("GA response is not a JSON array")

    pairs: list[dict[str, str]] = []
    for index, item in enumerate(payload):
        try:
            pairs.append(_normalize_ga_pair(item, index=index))
        except ValueError:
            continue
    if not pairs:
        raise ValueError("no valid GA pairs parsed")
    if len(pairs) > expected:
        pairs = pairs[:expected]
    return pairs


def parse_questions(text: str, *, expected: int | None = None) -> list[str]:
    payload = extract_json_payload(text)
    questions: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str) and item.strip():
                questions.append(item.strip())
            elif isinstance(item, dict):
                for key in ("question", "q", "text"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        questions.append(value.strip())
                        break
    elif isinstance(payload, dict):
        for key in ("questions", "items", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return parse_questions(json.dumps(value), expected=expected)
    if not questions:
        raise ValueError("no questions parsed from LLM output")
    if expected is not None and expected > 0:
        questions = questions[:expected]
    return questions


def apply_question_mark_dropout(
    questions: list[str],
    probability: float,
    rng: random.Random,
) -> list[str]:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0.0, 1.0]")
    result: list[str] = []
    for question in questions:
        trimmed = question.rstrip()
        if (
            probability > 0
            and trimmed.endswith(("?", "？"))
            and rng.random() < probability
        ):
            trimmed = trimmed[:-1].rstrip()
        result.append(trimmed)
    return result


def _parse_plain_or_json_field(text: str, *, keys: tuple[str, ...], label: str) -> str:
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError(f"empty {label}")
    fence = _FENCE_RE.search(cleaned)
    if fence and cleaned.strip().startswith("```"):
        cleaned = fence.group(1).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(payload, str) and payload.strip():
        return payload.strip()
    value = cleaned.strip()
    if not value:
        raise ValueError(f"empty {label} after cleanup")
    return value


def parse_answer(text: str) -> str:
    # Prefer plain answer text; if model returns {"answer": "..."} keep the value.
    return _parse_plain_or_json_field(
        text,
        keys=("answer", "output", "response", "text"),
        label="answer",
    )


def parse_cot(text: str) -> str:
    return _parse_plain_or_json_field(
        text,
        keys=("cot", "chain_of_thought", "reasoning", "thinking", "text"),
        label="cot",
    )


def parse_judge_response(text: str, *, pass_threshold: float = 0.6) -> dict[str, Any]:
    """Parse upstream-style LLM judge output ``{score, reason}``.

    Score is clamped to ``[0.0, 1.0]``. ``is_correct`` is ``score >= pass_threshold``.
    """
    if not 0.0 <= pass_threshold <= 1.0:
        raise ValueError("pass_threshold must be in [0.0, 1.0]")

    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("empty judge response")

    payload: Any = None
    try:
        payload = extract_json_payload(cleaned)
    except ValueError:
        payload = None

    score: float | None = None
    reason = ""

    if isinstance(payload, dict):
        raw_score = payload.get("score", payload.get("correctness"))
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            score = float(raw_score)
        elif isinstance(raw_score, str) and raw_score.strip():
            try:
                score = float(raw_score.strip())
            except ValueError:
                score = None
        raw_reason = payload.get("reason", payload.get("explanation", ""))
        if isinstance(raw_reason, str):
            reason = raw_reason.strip()
    elif isinstance(payload, list) and payload:
        # Paper Appendix A shape: [{"correctness": "3"}]
        first = payload[0]
        if isinstance(first, dict):
            return parse_judge_response(
                json.dumps(first),
                pass_threshold=pass_threshold,
            )

    if score is None:
        match = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
        if not match:
            raise ValueError(f"unable to parse judge score from: {cleaned[:200]}")
        score = float(match.group(1))

    # Accept accidental 0-5 / 0-100 scales from alternate prompts.
    if score > 1.0:
        if score <= 5.0:
            score = score / 5.0
        elif score <= 100.0:
            score = score / 100.0
    score = max(0.0, min(1.0, score))
    # Normalize to one decimal like upstream anchors.
    score = round(score + 1e-8, 1)

    if not reason:
        reason = cleaned.strip()
    return {
        "score": score,
        "is_correct": score >= pass_threshold,
        "reason": reason,
    }


def format_ga_instruction(genre: str, audience: str) -> str:
    return (
        "## Special Requirements - Genre & Audience Perspective Questioning:\n"
        "Adjust your questioning approach and question style based on the following "
        "genre and audience combination:\n\n"
        f"**Target Genre**: {genre}\n"
        f"**Target Audience**: {audience}\n\n"
        "Please ensure:\n"
        "1. The question should fully conform to the style, focus, depth, and other "
        'attributes defined by the genre.\n'
        "2. The question should consider the knowledge level, cognitive characteristics, "
        "and potential points of interest of the audience.\n"
        "3. Propose questions from the perspective and needs of this audience group.\n"
        "4. Maintain the specificity and practicality of the questions.\n"
        "5. The question should have clarity and specificity, avoiding being too broad "
        "or vague."
    )


def format_ga_pair_label(pair: dict[str, str]) -> tuple[str, str]:
    genre = f"{pair['genre_title']}: {pair['genre_description']}"
    audience = f"{pair['audience_title']}: {pair['audience_description']}"
    return genre, audience
