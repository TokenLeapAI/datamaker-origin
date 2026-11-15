"""EM / F1 metrics adapted from GainRAG ``evaluation/evaluation.py``."""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    """Lower text and remove punctuation, articles, and extra whitespace."""

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value, flags=re.UNICODE)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def regex_match(text: str, pattern: str) -> bool:
    try:
        compiled = re.compile(
            normalize_answer(pattern),
            flags=re.IGNORECASE | re.UNICODE | re.MULTILINE,
        )
    except re.error:
        return False
    return compiled.search(normalize_answer(text)) is not None


def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def em_max_over_ground_truths(
    prediction: str,
    ground_truths: list[str],
    *,
    regex: bool = True,
) -> int:
    if not ground_truths:
        return 0
    scores = [
        regex_match(prediction, gt) if regex else exact_match_score(prediction, gt)
        for gt in ground_truths
    ]
    return 1 if any(scores) else 0


def f1_max_over_ground_truths(prediction: str, ground_truths: list[str]) -> float:
    if not ground_truths:
        return 0.0
    return max(f1_score(prediction, gt) for gt in ground_truths)
