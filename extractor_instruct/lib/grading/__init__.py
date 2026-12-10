"""AirQA 19-function grading harness (separate from synthesis)."""

from __future__ import annotations

import logging
import traceback
from typing import Any, Callable

from lib.grading.formula_functions import eval_complex_math_formula_with_llm
from lib.grading.llm_functions import (
    configure_llm_judge,
    eval_candidate_reference_answer_with_llm,
    eval_partial_scoring_points_with_llm,
    eval_reference_answer_and_scoring_points_with_llm,
    eval_reference_answer_with_llm,
    eval_scoring_points_with_llm,
)
from lib.grading.logical_functions import (
    eval_conjunction,
    eval_disjunction,
    eval_negation,
)
from lib.grading.match_functions import (
    eval_bool_exact_match,
    eval_float_exact_match,
    eval_int_exact_match,
    eval_string_exact_match,
    eval_string_fuzzy_match,
    eval_structured_object_exact_match,
)
from lib.grading.retrieval_functions import eval_paper_relevance_with_reference_answer
from lib.grading.set_functions import (
    eval_element_included,
    eval_element_list_included,
    eval_element_list_overlap,
)

logger = logging.getLogger(__name__)

EvalFn = Callable[..., float]

LLM_EVAL_FUNCS = frozenset(
    {
        "eval_reference_answer_with_llm",
        "eval_candidate_reference_answer_with_llm",
        "eval_partial_scoring_points_with_llm",
        "eval_scoring_points_with_llm",
        "eval_reference_answer_and_scoring_points_with_llm",
        "eval_complex_math_formula_with_llm",
    }
)

REGISTRY: dict[str, EvalFn] = {
    "eval_string_exact_match": eval_string_exact_match,
    "eval_string_fuzzy_match": eval_string_fuzzy_match,
    "eval_bool_exact_match": eval_bool_exact_match,
    "eval_int_exact_match": eval_int_exact_match,
    "eval_float_exact_match": eval_float_exact_match,
    "eval_structured_object_exact_match": eval_structured_object_exact_match,
    "eval_element_included": eval_element_included,
    "eval_element_list_included": eval_element_list_included,
    "eval_element_list_overlap": eval_element_list_overlap,
    "eval_paper_relevance_with_reference_answer": eval_paper_relevance_with_reference_answer,
    "eval_reference_answer_with_llm": eval_reference_answer_with_llm,
    "eval_candidate_reference_answer_with_llm": eval_candidate_reference_answer_with_llm,
    "eval_partial_scoring_points_with_llm": eval_partial_scoring_points_with_llm,
    "eval_scoring_points_with_llm": eval_scoring_points_with_llm,
    "eval_reference_answer_and_scoring_points_with_llm": eval_reference_answer_and_scoring_points_with_llm,
    "eval_complex_math_formula_with_llm": eval_complex_math_formula_with_llm,
    "eval_conjunction": eval_conjunction,
    "eval_disjunction": eval_disjunction,
    "eval_negation": eval_negation,
}


class ObjectiveOnlySkip(Exception):
    """Raised when an LLM evaluator is hit under objective_only mode."""


def uses_llm_evaluator(eval_func: str, eval_kwargs: dict[str, Any] | None = None) -> bool:
    if eval_func in LLM_EVAL_FUNCS:
        return True
    kwargs = eval_kwargs or {}
    if eval_func in {"eval_conjunction", "eval_disjunction"}:
        return any(
            uses_llm_evaluator(name, kw)
            for name, kw in zip(
                kwargs.get("eval_func_list") or [],
                kwargs.get("eval_kwargs_list") or [],
            )
        )
    if eval_func == "eval_negation":
        nested = kwargs.get("eval_func")
        nested_kwargs = kwargs.get("eval_kwargs") or {}
        return bool(nested) and uses_llm_evaluator(str(nested), nested_kwargs)
    return False


def evaluate_airqa(
    pred_answer: Any,
    gold: dict[str, Any],
    *,
    objective_only: bool = False,
) -> float:
    """Score one prediction against a gold AirQA example (0.0 or 1.0)."""
    if str(pred_answer).upper().startswith("[ERROR]:"):
        return 0.0
    evaluator = gold.get("evaluator") or {}
    function_name = evaluator.get("eval_func")
    if not isinstance(function_name, str):
        raise ValueError("gold.evaluator.eval_func must be a string")
    eval_kwargs = evaluator.get("eval_kwargs") or {}
    if not isinstance(eval_kwargs, dict):
        raise ValueError("gold.evaluator.eval_kwargs must be an object")

    if objective_only and uses_llm_evaluator(function_name, eval_kwargs):
        raise ObjectiveOnlySkip(function_name)

    eval_func = REGISTRY.get(function_name)
    if eval_func is None:
        raise KeyError(f"Unknown evaluation function: {function_name}")

    try:
        return float(eval_func(pred_answer, **eval_kwargs))
    except ObjectiveOnlySkip:
        raise
    except Exception as exc:
        logger.error(traceback.format_exc())
        logger.error("Error during evaluation %s: %s", function_name, exc)
        return 0.0


__all__ = [
    "LLM_EVAL_FUNCS",
    "ObjectiveOnlySkip",
    "REGISTRY",
    "configure_llm_judge",
    "evaluate_airqa",
    "uses_llm_evaluator",
]
