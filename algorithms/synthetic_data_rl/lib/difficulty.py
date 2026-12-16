"""Difficulty classification and harder/easier rewriting."""

from __future__ import annotations

import logging
import random
from typing import Any, Callable

from lib.generate import majority_vote_output, parse_example_response
from lib.gsm8k_eval import answers_equal

logger = logging.getLogger(__name__)


def classify_sample(
    *,
    sample: dict[str, Any],
    output_instruction: str,
    chat_fn: Callable[[str], str],
) -> dict[str, Any]:
    prompt = f"{sample['input']}{output_instruction}"
    prediction = chat_fn(prompt)
    correct = answers_equal(prediction, sample["output"])
    status = "solved" if correct else "unsolved"
    out = dict(sample)
    out["difficulty_status"] = status
    out["classify_prediction"] = prediction
    out["classify_correct"] = correct
    return out


def rewrite_sample(
    *,
    sample: dict[str, Any],
    mode: str,
    prompt_template: str,
    output_instruction: str,
    majority_votes: int,
    chat_fn: Callable[[str], str],
    vote_chat_fn: Callable[[str], str],
    rng: random.Random,
    max_parse_attempts: int = 2,
) -> dict[str, Any] | None:
    if mode not in {"harder", "easier"}:
        raise ValueError(f"Unknown rewrite mode: {mode}")
    current = {
        "input": sample["input"],
        "output": sample["output"],
    }
    prompt = prompt_template.replace("{sample}", str(current))
    parsed = None
    for attempt in range(1, max_parse_attempts + 1):
        raw = chat_fn(prompt)
        parsed = parse_example_response(raw)
        if parsed:
            break
        logger.warning(
            "%s rewrite parse attempt %d/%d failed for input=%r",
            mode,
            attempt,
            max_parse_attempts,
            sample["input"][:80],
        )
    if not parsed:
        return None
    voted = majority_vote_output(
        example_input=parsed["input"],
        seed_output=parsed["output"],
        output_instruction=output_instruction,
        n=majority_votes,
        chat_fn=vote_chat_fn,
        rng=rng,
    )
    if not voted:
        logger.warning("%s rewrite majority vote failed", mode)
        return None
    return {
        "input": voted["input"],
        "output": voted["output"],
        "source": mode,
        "parent_input": sample["input"],
        "parent_status": sample.get("difficulty_status"),
        "vote_answer": voted["vote_answer"],
        "teacher_outputs": voted["all_mode_outputs"],
        "passage_preview": sample.get("passage_preview"),
    }


def adapt_difficulty(
    *,
    classified: list[dict[str, Any]],
    harder_prompt: str,
    easier_prompt: str,
    output_instruction: str,
    majority_votes: int,
    chat_fn: Callable[[str], str],
    vote_chat_fn: Callable[[str], str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    adapted: list[dict[str, Any]] = []
    for sample in classified:
        status = sample.get("difficulty_status")
        if status == "solved":
            rewritten = rewrite_sample(
                sample=sample,
                mode="harder",
                prompt_template=harder_prompt,
                output_instruction=output_instruction,
                majority_votes=majority_votes,
                chat_fn=chat_fn,
                vote_chat_fn=vote_chat_fn,
                rng=rng,
            )
        elif status == "unsolved":
            rewritten = rewrite_sample(
                sample=sample,
                mode="easier",
                prompt_template=easier_prompt,
                output_instruction=output_instruction,
                majority_votes=majority_votes,
                chat_fn=chat_fn,
                vote_chat_fn=vote_chat_fn,
                rng=rng,
            )
        else:
            continue
        if rewritten:
            adapted.append(rewritten)
            logger.info(
                "Adapted %s sample from parent status=%s",
                rewritten["source"],
                status,
            )
    return adapted
