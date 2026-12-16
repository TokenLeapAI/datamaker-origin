"""Majority-vote validation and answer comparison (exact-match / llm_judge)."""

from __future__ import annotations

import logging
import random
from collections import Counter
from typing import Any, Callable

from lib.parse import answers_match, extract_answer

logger = logging.getLogger(__name__)


def majority_vote_output(
    *,
    sample: dict[str, str],
    candidate_outputs: list[str],
    answer_tag: str,
    numeric_tolerance: float | None,
    rng: random.Random,
) -> str:
    """
    Vote over extracted answers; return the full output string whose extracted
    answer matches the mode. Falls back to original sample output on failure.
    """
    responses = list(candidate_outputs)
    if sample.get("output"):
        responses.append(sample["output"])

    pairs: list[tuple[str, str]] = []
    for response in responses:
        extracted = extract_answer(response, answer_tag)
        if extracted is None:
            continue
        pairs.append((response, extracted))

    if len(pairs) < 2:
        logger.warning(
            "Majority vote: only %d valid extracted answers; keeping original output",
            len(pairs),
        )
        return sample["output"]

    normalized: list[str] = []
    for _, ans in pairs:
        key = ans.strip()
        if numeric_tolerance is not None and numeric_tolerance > 0:
            try:
                key = str(float(ans))
            except (ValueError, TypeError):
                pass
        normalized.append(key)

    counts = Counter(normalized)
    mode_key, _ = counts.most_common(1)[0]
    mode_indices = [i for i, key in enumerate(normalized) if key == mode_key]
    selected_idx = rng.choice(mode_indices)
    return pairs[selected_idx][0]


def compare_prediction_with_question(
    *,
    question: str,
    ground_truth: str,
    prediction: str,
    answer_tag: str,
    comparison_method: str,
    numeric_tolerance: float | None,
    llm_judge_fn: Callable[[str, str, str], bool] | None = None,
) -> bool:
    gt_ans = extract_answer(ground_truth, answer_tag)
    pred_ans = extract_answer(prediction, answer_tag)
    if gt_ans is None or pred_ans is None:
        gt_ans = ground_truth.strip()
        pred_ans = prediction.strip()

    if comparison_method == "exact_match":
        return answers_match(pred_ans, gt_ans, numeric_tolerance=numeric_tolerance)
    if comparison_method == "llm_judge":
        if llm_judge_fn is None:
            raise ValueError("llm_judge_fn required when comparison_method=llm_judge")
        return llm_judge_fn(question, gt_ans, pred_ans)
    raise ValueError(f"Unsupported comparison_method: {comparison_method}")


def score_sample(
    *,
    sample: dict[str, str],
    predictions: list[str],
    answer_tag: str,
    comparison_method: str,
    numeric_tolerance: float | None,
    llm_judge_fn: Callable[[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    results = [
        compare_prediction_with_question(
            question=sample["input"],
            ground_truth=sample["output"],
            prediction=pred,
            answer_tag=answer_tag,
            comparison_method=comparison_method,
            numeric_tolerance=numeric_tolerance,
            llm_judge_fn=llm_judge_fn,
        )
        for pred in predictions
    ]
    score = sum(1 for ok in results if ok) / max(len(results), 1)
    correct = [pred for pred, ok in zip(predictions, results) if ok]
    return {
        **sample,
        "score": score,
        "correct_predictions": correct,
        "all_predictions": predictions,
    }


def categorize_by_score(
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split scored samples into solved / learnable / unsolved."""
    solved: list[dict[str, Any]] = []
    learnable: list[dict[str, Any]] = []
    unsolved: list[dict[str, Any]] = []
    for sample in samples:
        score = float(sample["score"])
        if score == 1.0:
            solved.append(sample)
        elif score == 0.0:
            unsolved.append(sample)
        else:
            learnable.append(sample)
    return solved, learnable, unsolved
