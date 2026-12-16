"""Paper-title relevance evaluator (ported from OpenDFM/AirQA)."""

from __future__ import annotations

from typing import Any

from lib.grading.fuzz_utils import fuzz


def eval_paper_relevance_with_reference_answer(
    pred: Any,
    question: str,
    reference_answer: str | list[str],
    threshold: int = 95,
    **kwargs: Any,
) -> float:
    del question, kwargs  # signature parity with upstream
    pred_s = str(pred).lower()
    if isinstance(reference_answer, str):
        return float(fuzz.ratio(pred_s, reference_answer.lower()) >= threshold)
    return float(
        any(fuzz.ratio(pred_s, ra.lower()) >= threshold for ra in reference_answer)
    )
