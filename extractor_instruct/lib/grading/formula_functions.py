"""Math-formula LLM judge (ported from OpenDFM/AirQA)."""

from __future__ import annotations

from typing import Any

from lib.grading.llm_functions import (
    _default_model,
    _default_temperature,
    _eval_with_llm,
)


def eval_complex_math_formula_with_llm(
    pred: Any,
    formulas: str | list[str],
    question: str,
    llm_model: str | None = None,
    temperature: float | None = None,
    ignore_order: bool = True,
    **kwargs: Any,
) -> float:
    del kwargs
    formulas_str = (
        "\n".join(f"- {formula.strip()}" for formula in formulas)
        if isinstance(formulas, list)
        else formulas
    )
    order_word = "any" if ignore_order else "sequential"
    template = f"""You are an intelligent symbolic math solver who is expert in in determining whether the predicted LaTeX code is mathematically equivalent to the golden math formula provided, based on the given input question. You will be provided with the following information:
- [Question]: A raw question describing the problem context.
- [Reference Math Formula]: The correct math formula(s), expressed in LaTeX.
- [Predicted Latex Code]: The answer generated in LaTeX format.
**Your task is to:**
1. Determine if the predicted LaTeX code is mathematically equivalent to the reference math formula(s).
2. If the reference math formula is a list of formulas, ensure the predicted answer contains all of these formulas in {order_word} order.
3. Your judgment must be based on mathematical equivalence, not string-level similarity.
**Final Output Format:**
- You must provide the final decision in the following format:
```txt
True/False
```
- Wrap the output decision (only "True" or "False") with triple backticks. Any additional text or characters outside this format will be considered invalid.
**Suggested Evaluation Process:**
- Analyze the input question and reference math formula step-by-step.
- Check each component of the predicted LaTeX code against the reference formula(s).
- Confirm mathematical equivalence or identify discrepancies.
Now, let's start!

[Question]: {question}
[Reference Math Formula]: Here is the complex math formula:
{formulas_str}
[Predicted LaTeX Code]: {str(pred)}

Let's reason step-by-step, then provide the final judgment.
Now, let's start!
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )
