"""Instructor LLM generation, JSON parse, and majority-vote consensus."""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from typing import Any, Callable

from lib.gsm8k_eval import extract_answer

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = _JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    blob = cleaned[start : end + 1]
    try:
        parsed = json.loads(blob)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    try:
        import ast

        parsed = ast.literal_eval(blob)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass
    # Fall back when values use messy quoting: scan for input/output fields.
    match = re.search(
        r"""['"]input['"]\s*:\s*['"](.*?)['"]\s*,\s*['"]output['"]\s*:\s*['"](.*?)['"]""",
        blob,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return {"input": match.group(1), "output": match.group(2)}
    return None


def normalize_example(raw: dict[str, Any] | None) -> dict[str, str] | None:
    if not raw:
        return None
    lower_map = {str(k).lower(): v for k, v in raw.items()}
    inp = lower_map.get("input")
    out = lower_map.get("output")
    if not isinstance(inp, str) or not inp.strip():
        return None
    if not isinstance(out, str) or not out.strip():
        return None
    return {"input": inp.strip(), "output": out.strip()}


def parse_example_response(text: str) -> dict[str, str] | None:
    return normalize_example(_extract_json_object(text))


def majority_vote_output(
    *,
    example_input: str,
    seed_output: str,
    output_instruction: str,
    n: int,
    chat_fn: Callable[[str], str],
    rng: random.Random,
) -> dict[str, Any] | None:
    """Sample n instructor responses and pick a majority-agreeing answer.

    Mirrors ``majority_voting`` in the source generator: append the seed output,
    extract answers, take the mode, then randomly choose among mode responses.
    """
    prompt = f"{example_input}{output_instruction}"
    responses: list[str] = []
    for _ in range(n):
        responses.append(chat_fn(prompt))
    responses.append(seed_output)

    answers: list[str] = []
    answer_to_responses: dict[str, list[str]] = {}
    for response in responses:
        answer = extract_answer(response)
        if answer is None:
            continue
        answers.append(answer)
        answer_to_responses.setdefault(answer, []).append(response)

    if not answers:
        logger.warning("Majority vote failed: no extractable answers")
        return None

    counts = Counter(answers)
    mode_answer, _ = counts.most_common(1)[0]
    mode_responses = answer_to_responses[mode_answer]
    chosen = rng.choice(mode_responses)
    return {
        "input": example_input,
        "output": chosen,
        "vote_answer": mode_answer,
        "vote_count": counts[mode_answer],
        "vote_total": len(answers),
        "all_mode_outputs": mode_responses,
    }


def generate_initial_samples(
    *,
    num_initial: int,
    passages: list[str],
    demos: list[dict[str, str]],
    pattern: str | None,
    generate_prompt_template: str,
    task_description: str,
    input_format: str,
    output_format: str,
    majority_votes: int,
    chat_fn: Callable[[str], str],
    vote_chat_fn: Callable[[str], str],
    rng: random.Random,
    max_attempts_factor: int = 3,
) -> list[dict[str, Any]]:
    """Generate N grounded samples with majority-vote outputs."""
    if not passages:
        raise ValueError("Need at least one retrieved passage for generation")

    samples: list[dict[str, Any]] = []
    max_attempts = max(num_initial * max_attempts_factor, num_initial)
    attempt = 0
    while len(samples) < num_initial and attempt < max_attempts:
        attempt += 1
        passage = passages[(len(samples) + attempt - 1) % len(passages)]
        demo_blob = ""
        if demos:
            chosen = rng.sample(demos, k=min(1, len(demos)))
            demo_blob = "\n".join(
                f"- input: {d['input']}\n  output: {d['output']}" for d in chosen
            )
        prompt = (
            generate_prompt_template.replace("{task_description}", task_description)
            .replace("{input_format}", input_format or "(none)")
            .replace("{output_format}", output_format)
            .replace("{pattern}", pattern or "(no pattern summary)")
            .replace("{demos}", demo_blob or "(no demonstration examples)")
            .replace("{passage}", passage[:2048])
        )
        raw = chat_fn(prompt)
        parsed = parse_example_response(raw)
        if not parsed:
            logger.warning("Initial gen attempt %d: failed to parse JSON example", attempt)
            continue
        voted = majority_vote_output(
            example_input=parsed["input"],
            seed_output=parsed["output"],
            output_instruction=output_format,
            n=majority_votes,
            chat_fn=vote_chat_fn,
            rng=rng,
        )
        if not voted:
            logger.warning("Initial gen attempt %d: majority vote failed", attempt)
            continue
        record = {
            "input": voted["input"],
            "output": voted["output"],
            "source": "initial",
            "passage_preview": passage[:240],
            "vote_answer": voted["vote_answer"],
            "teacher_outputs": voted["all_mode_outputs"],
        }
        samples.append(record)
        logger.info(
            "Initial sample %d/%d (vote %s, %d/%d)",
            len(samples),
            num_initial,
            voted["vote_answer"],
            voted["vote_count"],
            voted["vote_total"],
        )
    if len(samples) < num_initial:
        raise RuntimeError(
            f"Only generated {len(samples)}/{num_initial} initial samples "
            f"after {attempt} attempts"
        )
    return samples
