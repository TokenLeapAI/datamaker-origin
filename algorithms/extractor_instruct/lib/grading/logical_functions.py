"""Logical composition evaluators (ported from OpenDFM/AirQA)."""

from __future__ import annotations

from typing import Any

from lib.grading.match_functions import try_parse_list


def _lookup(eval_func: str):
    from lib.grading import REGISTRY

    fn = REGISTRY.get(eval_func)
    if fn is None:
        raise KeyError(
            f"Evaluation function `{eval_func}` not found in grading registry"
        )
    return fn


def eval_conjunction(
    pred: Any,
    eval_func_list: list[str],
    eval_kwargs_list: list[dict[str, Any]],
) -> float:
    pred_list = try_parse_list(pred)
    if len(pred_list) != len(eval_func_list):
        return 0.0
    for pred_i, eval_func, eval_kwargs in zip(
        pred_list, eval_func_list, eval_kwargs_list
    ):
        if float(_lookup(eval_func)(pred_i, **eval_kwargs)) < 0.5:
            return 0.0
    return 1.0


def eval_disjunction(
    pred: Any,
    eval_func_list: list[str],
    eval_kwargs_list: list[dict[str, Any]],
) -> float:
    pred_list = try_parse_list(pred)
    if len(pred_list) != len(eval_func_list):
        return 0.0
    for pred_i, eval_func, eval_kwargs in zip(
        pred_list, eval_func_list, eval_kwargs_list
    ):
        if float(_lookup(eval_func)(pred_i, **eval_kwargs)) > 0.5:
            return 1.0
    return 0.0


def eval_negation(
    pred: Any,
    eval_func: str,
    eval_kwargs: dict[str, Any],
) -> float:
    result = float(_lookup(eval_func)(pred, **eval_kwargs))
    return 1.0 - result
