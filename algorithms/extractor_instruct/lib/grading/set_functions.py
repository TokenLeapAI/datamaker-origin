"""Set / inclusion evaluators (ported from OpenDFM/AirQA)."""

from __future__ import annotations

from typing import Any

from lib.grading.match_functions import (
    eval_float_exact_match,
    eval_int_exact_match,
    eval_string_exact_match,
    eval_string_fuzzy_match,
    eval_structured_object_exact_match,
    try_parse_list,
)


def eval_element_included(
    pred: Any,
    gold: list[Any],
    element_type: str = "str",
    ndigits: int = 2,
    tolerance: float = 1e-6,
    fuzz_method: str = "ratio",
    threshold: int = -1,
    lowercase: bool = False,
    ignore_blank: bool = False,
    **kwargs: Any,
) -> float:
    if element_type == "str":
        if threshold > 0:
            return float(
                any(
                    eval_string_fuzzy_match(
                        pred,
                        g,
                        fuzz_method=fuzz_method,
                        threshold=threshold,
                        lowercase=lowercase,
                        ignore_blank=ignore_blank,
                        **kwargs,
                    )
                    for g in gold
                )
            )
        return float(
            any(
                eval_string_exact_match(
                    pred, g, lowercase=lowercase, ignore_blank=ignore_blank, **kwargs
                )
                for g in gold
            )
        )
    if element_type == "int":
        return float(any(eval_int_exact_match(pred, g, **kwargs) for g in gold))
    if element_type == "float":
        return float(
            any(
                eval_float_exact_match(
                    pred, g, ndigits=ndigits, tolerance=tolerance, **kwargs
                )
                for g in gold
            )
        )
    return float(
        any(
            eval_structured_object_exact_match(
                pred,
                g,
                ndigits=ndigits,
                tolerance=tolerance,
                fuzz_method=fuzz_method,
                threshold=threshold,
                lowercase=lowercase,
                ignore_blank=ignore_blank,
                **kwargs,
            )
            for g in gold
        )
    )


def eval_element_list_included(pred: Any, gold: list[Any], **kwargs: Any) -> float:
    pred_list = try_parse_list(pred)
    return float(all(eval_element_included(p, gold, **kwargs) for p in pred_list))


def eval_element_list_overlap(
    pred: Any,
    gold: list[Any],
    count: int = 1,
    **kwargs: Any,
) -> float:
    pred_list = try_parse_list(pred)
    distinct: set[str] = set()
    for item in pred_list:
        if eval_element_included(item, gold, **kwargs) > 0.5:
            distinct.add(str(item))
            if len(distinct) >= count:
                return 1.0
    return 0.0
