"""Objective match evaluators (ported from OpenDFM/AirQA)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from lib.grading.fuzz_utils import fuzz


def eval_string_exact_match(
    pred: str,
    gold: str,
    lowercase: bool = False,
    ignore_blank: bool = False,
    **kwargs: Any,
) -> float:
    pred_s, gold_s = str(pred).strip(), str(gold).strip()
    if ignore_blank:
        pred_s, gold_s = re.sub(r"\s+", "", pred_s), re.sub(r"\s+", "", gold_s)
    if lowercase:
        return float(pred_s.lower() == gold_s.lower())
    return float(pred_s == gold_s)


def eval_string_fuzzy_match(
    pred: str,
    gold: str,
    fuzz_method: str = "ratio",
    threshold: int = 95,
    ignore_blank: bool = False,
    lowercase: bool = False,
    **kwargs: Any,
) -> float:
    pred_s, gold_s = str(pred).strip(), str(gold).strip()
    fuzz_function = getattr(fuzz, fuzz_method)
    if ignore_blank:
        if fuzz_method in {"token_sort_ratio", "token_set_ratio"}:
            pred_s, gold_s = re.sub(r"\s+", " ", pred_s), re.sub(r"\s+", " ", gold_s)
        else:
            pred_s, gold_s = re.sub(r"\s+", "", pred_s), re.sub(r"\s+", "", gold_s)
    left = pred_s.lower() if lowercase else pred_s
    right = gold_s.lower() if lowercase else gold_s
    return float(fuzz_function(left, right) >= threshold)


def eval_bool_exact_match(pred: Any, gold: bool, **kwargs: Any) -> float:
    try:
        if isinstance(pred, bool):
            return float(bool(pred) == bool(gold))
        if isinstance(pred, int):
            if int(pred) not in (0, 1):
                return 0.0
            return float(bool(pred) == bool(gold))
        if isinstance(pred, float):
            if float(pred) not in (0.0, 1.0):
                return 0.0
            return float(bool(pred) == bool(gold))
        pred_s = str(pred)
        if pred_s.lower() in {"true", "1", "yes", "y", "t"}:
            parsed = True
        elif pred_s.lower() in {"false", "0", "no", "n", "f"}:
            parsed = False
        else:
            return 0.0
        return float(bool(parsed) == bool(gold))
    except Exception:
        return 0.0


def eval_int_exact_match(pred: Any, gold: int, **kwargs: Any) -> float:
    try:
        return float(int(pred) == int(gold))
    except Exception:
        return 0.0


def eval_float_exact_match(
    pred: Any,
    gold: float,
    ndigits: int | None = None,
    tolerance: float = 1e-6,
    **kwargs: Any,
) -> float:
    try:
        pred_float = float(pred)
        gold_float = float(gold)
        if ndigits is not None:
            pred_float = round(pred_float, ndigits)
            gold_float = round(gold_float, ndigits)
        return float(math.isclose(pred_float, gold_float, rel_tol=tolerance))
    except Exception:
        return 0.0


def try_parse_list(s: Any) -> list[Any]:
    if isinstance(s, list):
        return s
    if isinstance(s, tuple):
        return list(s)
    if isinstance(s, set):
        return list(s)
    try:
        parsed = eval(s)  # noqa: S307 — AirQA-compatible structured answer parse
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, tuple):
            return list(parsed)
        if isinstance(parsed, set):
            return list(parsed)
        return [s]
    except Exception:
        return [s]


def try_parse_dict(s: Any) -> dict[str, Any]:
    if isinstance(s, dict):
        return s
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = eval(s)  # noqa: S307 — AirQA-compatible structured answer parse
        if isinstance(parsed, dict):
            return parsed
        return {}
    except Exception:
        return {}


def eval_structured_object_exact_match(
    pred: Any,
    gold: Any,
    **kwargs: Any,
) -> float:
    if isinstance(gold, list):
        pred_list = try_parse_list(pred)
        if not isinstance(pred_list, list) or len(pred_list) != len(gold):
            return 0.0
        if kwargs.get("ignore_order", False):
            pred_list = sorted(pred_list, key=lambda x: str(x))
            gold = sorted(gold, key=lambda x: str(x))
        for p, g in zip(pred_list, gold):
            if eval_structured_object_exact_match(p, g, **kwargs) < 0.5:
                return 0.0
        return 1.0

    if isinstance(gold, dict):
        pred_dict = try_parse_dict(pred)
        if not isinstance(pred_dict, dict) or len(pred_dict) != len(gold):
            return 0.0
        gold_items = gold
        if kwargs.get("lowercase", False):
            gold_items = {str(k).lower(): v for k, v in gold.items()}
            pred_dict = {str(k).lower(): v for k, v in pred_dict.items()}
        for key, value in gold_items.items():
            if key in pred_dict:
                pred_v = pred_dict[key]
            elif str(key) in pred_dict:
                pred_v = pred_dict[str(key)]
            else:
                return 0.0
            if eval_structured_object_exact_match(pred_v, value, **kwargs) < 0.5:
                return 0.0
        return 1.0

    if isinstance(gold, int):
        return eval_int_exact_match(pred, gold, **kwargs)
    if isinstance(gold, float):
        return eval_float_exact_match(pred, gold, **kwargs)

    threshold = kwargs.get("threshold", -1)
    if threshold and threshold > 0:
        return eval_string_fuzzy_match(pred, gold, **kwargs)
    return eval_string_exact_match(pred, gold, **kwargs)
