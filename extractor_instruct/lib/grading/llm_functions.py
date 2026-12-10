"""LLM-as-judge evaluators (ported from OpenDFM/AirQA; OpenAI-compatible via chat_fn)."""

from __future__ import annotations

import re
from typing import Any, Callable

JudgeChatFn = Callable[..., str]

_judge_chat_fn: JudgeChatFn | None = None
_default_model = "qwen/qwen3.5-flash-02-23"
_default_temperature = 0.0


def configure_llm_judge(
    chat_fn: JudgeChatFn | None,
    *,
    model: str,
    temperature: float,
) -> None:
    global _judge_chat_fn, _default_model, _default_temperature
    _judge_chat_fn = chat_fn
    _default_model = model
    _default_temperature = temperature


def _eval_with_llm(template: str, llm_model: str, temperature: float, target: str = "true") -> float:
    if _judge_chat_fn is None:
        raise RuntimeError(
            "LLM judge is not configured. Run with objective_only=false "
            "and configure an OpenAI-compatible judge chat_fn."
        )
    parts = template.split("\n\n")
    system_msg = parts[0].strip()
    user_msg = "\n\n".join(parts[1:]).strip()
    del llm_model, temperature  # model/temp come from configured chat_fn / eval config
    llm_output = _judge_chat_fn(
        system=system_msg,
        prompt=user_msg,
        prompt_name="eval_judge",
    )
    matched = re.findall(r"```(?:txt)?\s*(.*?)\s*```", llm_output, re.DOTALL)
    if not matched:
        return 0.0
    final_judgement = matched[-1].strip().lower()
    return 1.0 if final_judgement == target else 0.0


def eval_reference_answer_with_llm(
    pred: Any,
    reference_answer: str,
    question: str,
    llm_model: str | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> float:
    del kwargs
    template = f"""You are an intelligent judgement system who is expert in determining whether a predicted answer matches the reference answer in terms of semantic meaning and intent, based on the input question. You will be given the raw question, the reference answer, and the predicted answer. And you need to provide the final decision with the following format:
```txt
True/False
```
Notice that:
1. Remember to wrap the final judgement with triple backticks.
2. The final decision string must exactly be "True" or "False" without any extra character or punctuation. Any other text will be considered as incorrect.
3. The structure and format of the predicted answer do not matter. We only care about the semantic content, compared to the reference answer. Minor differences in grammar, structure, or formatting should be ignored if the core meaning is preserved.
Now, let's start!

[Question]: {question}
[Reference Answer]: {reference_answer}
[Predicted Answer]: {str(pred)}

Let's think step-by-step, and then provide the final judgement.
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )


def eval_candidate_reference_answer_with_llm(
    pred: Any,
    candidate_reference_answers: list[str],
    question: str,
    llm_model: str | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> float:
    del kwargs
    num = len(candidate_reference_answers)
    candidates = "\n\n".join(
        f"## Candidate Reference Answer {idx + 1}\n{cra.strip()}"
        for idx, cra in enumerate(candidate_reference_answers)
    )
    template = f"""You are an intelligent judgement system who is expert in determining whether a predicted answer matches anyone of the candidate reference answers in terms of semantic meaning and intent, based on the input question. You will be given the raw question, all candidate reference answers, and the predicted answer. And you need to provide the final decision with the following format:
```txt
True/False
```
Notice that:
1. Remember to wrap the final judgement with triple backticks.
2. The final decision string must exactly be "True" or "False" without any extra character or punctuation. Any other text will be considered as incorrect.
3. The structure and format of the predicted answer do not matter. We only care about the semantic content, compared to the candidate reference answers. Minor differences in grammar, structure, or formatting should be ignored if the core meaning is preserved.
4. The predicted answer is considered correct IF AND ONLY IF it matches anyone of the candidate reference answers.
Now, let's start!

[Question]: {question}
[Candidate Reference Answers]: In total, there are {num} candidate reference answers:
{candidates}

[Predicted Answer]: {str(pred)}

Let's think step-by-step, and then provide the final judgement.
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )


def eval_partial_scoring_points_with_llm(
    pred: Any,
    scoring_points: list[str],
    question: str,
    count: int = 1,
    llm_model: str | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> float:
    del kwargs
    if not (0 < count < len(scoring_points)):
        raise ValueError(
            f"count must be >0 and < len(scoring_points)={len(scoring_points)}"
        )
    num = len(scoring_points)
    points = "\n".join(f"- {sp.strip()}" for sp in scoring_points)
    template = f"""You are an intelligent judgement system who is expert in determining whether a predicted answer mentions each of the scoring points for the input question. You will be given the raw question, all scoring points, and the predicted answer. The predicted answer is considered correct IF AND ONLY IF at least {count} scoring point{' is' if count == 1 else 's are'} mentioned. And you need to provide the final decision with the following format:
```txt
True/False
```
Notice that:
1. Remember to wrap the final judgement with triple backticks.
2. The final decision string must exactly be "True" or "False" without any extra character or punctuation. Any other text will be considered as incorrect.
3. The predicted answer is only considered as correct IF AND ONLY IF the predicted answer correctly mentions at least {count} scoring point{'' if count == 1 else 's'}.
4. The structure, format and order of the scoring points do not matter. We only care about the semantics and content.
Now, let's start!

[Question]: {question}
[Scoring points]: In total, there are {num} scoring points and the predicted answer needs to mention at least {count} of them:
{points}
[Predicted Answer]: {str(pred)}

Let's think step-by-step, and then provide the final judgement.
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )


def eval_scoring_points_with_llm(
    pred: Any,
    scoring_points: list[str],
    question: str,
    llm_model: str | None = None,
    temperature: float | None = None,
    ignore_order: bool = True,
    **kwargs: Any,
) -> float:
    del kwargs
    num = len(scoring_points)
    points = "\n".join(f"- {sp.strip()}" for sp in scoring_points)
    order_phrase = "structure, format and order" if ignore_order else "structure and format"
    template = f"""You are an intelligent judgement system who is expert in determining whether a predicted answer exactly mentions all required scoring points for the input question. You will be given the raw question, all required scoring points, and the predicted answer. And you need to provide the final decision with the following format:
```txt
True/False
```
Notice that:
1. Remember to wrap the final judgement with triple backticks.
2. The final decision string must exactly be "True" or "False" without any extra character or punctuation. Any other text will be considered as incorrect.
3. The predicted answer is only considered as correct IF AND ONLY IF the required scoring points are ALL mentioned in the predicted answer.
4. The {order_phrase} of the scoring points do not matter. We only care about the semantics and content.
Now, let's start!

[Question]: {question}
[Scoring points]: In total, there are {num} scoring points:
{points}
[Predicted Answer]: {str(pred)}

Let's think step-by-step, and then provide the final judgement.
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )


def eval_reference_answer_and_scoring_points_with_llm(
    pred: Any,
    reference_answer: str,
    scoring_points: list[str],
    question: str,
    llm_model: str | None = None,
    temperature: float | None = None,
    ignore_order: bool = True,
    **kwargs: Any,
) -> float:
    del kwargs
    num = len(scoring_points)
    points = "\n".join(f"- {sp.strip()}" for sp in scoring_points)
    order_phrase = "structure, format and order" if ignore_order else "structure and format"
    template = f"""You are an intelligent judgement system who is expert in determining whether a predicted answer matches the reference answer and mentions all required scoring points in terms of semantic meaning and intent, based on the input question. You will be given the raw question, the reference answer, all required scoring points, and the predicted answer. And you need to provide the final decision with the following format:
```txt
True/False
```
Notice that:
1. Remember to wrap the final judgement with triple backticks.
2. The final decision string must exactly be "True" or "False" without any extra character or punctuation. Any other text will be considered as incorrect.
3. The predicted answer is only considered as correct ONLY IF the required scoring points are ALL mentioned in the predicted answer.
4. The {order_phrase} of the scoring points do not matter. We only care about the semantics and content.
5. For comparison with the reference answer, minor differences in grammar, structure, or formatting should be ignored if the core meaning is preserved.
Now, let's start!

[Question]: {question}
[Reference Answer]: {reference_answer}
[Scoring Points]: In total, there are {num} scoring points:
{points}
[Predicted Answer]: {str(pred)}
"""
    return _eval_with_llm(
        template,
        llm_model or _default_model,
        temperature if temperature is not None else _default_temperature,
    )
