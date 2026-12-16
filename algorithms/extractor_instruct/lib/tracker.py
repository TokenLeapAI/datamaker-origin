"""Tracker stage: format QA into AirQA examples."""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable

from lib.io_utils import fill_prompt_template
from lib.parse import ParseError, parse_tracker

EVALUATOR_BLOCK = """## {function}

### Description
{description}

### Parameters
{parameters}

### Use Case(s)

{use_cases}
"""

USECASE_BLOCK = """#### Use Case {index}
{example}
{explanation}
"""

LLM_EVAL_FUNCS = {
    "eval_reference_answer_with_llm",
    "eval_candidate_reference_answer_with_llm",
    "eval_partial_scoring_points_with_llm",
    "eval_scoring_points_with_llm",
    "eval_reference_answer_and_scoring_points_with_llm",
    "eval_complex_math_formula_with_llm",
}


def build_evaluators_prompt(evaluations: dict[str, Any]) -> str:
    chunks: list[str] = []
    for name, evaluation in evaluations.items():
        use_cases = []
        for idx, usecase in enumerate(evaluation.get("use_cases") or [], start=1):
            use_cases.append(
                USECASE_BLOCK.format(
                    index=idx,
                    example=json.dumps(usecase.get("example", {}), ensure_ascii=False),
                    explanation=str(usecase.get("explanation") or ""),
                )
            )
        chunks.append(
            EVALUATOR_BLOCK.format(
                function=name,
                description=str(evaluation.get("description") or ""),
                parameters=json.dumps(
                    evaluation.get("parameters") or {}, ensure_ascii=False, indent=2
                ),
                use_cases="\n".join(use_cases) if use_cases else "(none)",
            )
        )
    return "\n".join(chunks)


def soft_validate_answer(example: dict[str, Any]) -> bool:
    """Lightweight gold check; LLM-based evaluators are accepted if parsed."""
    evaluator = example.get("evaluator") or {}
    func = evaluator.get("eval_func")
    kwargs = evaluator.get("eval_kwargs") or {}
    answer = example.get("answer")
    if func in LLM_EVAL_FUNCS:
        return True
    if func == "eval_paper_relevance_with_reference_answer":
        ref = kwargs.get("reference_answer")
        return isinstance(ref, str) and bool(ref.strip())
    if func == "eval_string_exact_match":
        gold = kwargs.get("gold")
        if not isinstance(gold, str):
            return False
        pred = str(answer)
        if kwargs.get("lowercase"):
            pred, gold = pred.lower(), gold.lower()
        if kwargs.get("ignore_blank"):
            pred, gold = pred.replace(" ", ""), gold.replace(" ", "")
        return pred == gold
    if func in {"eval_int_exact_match", "eval_bool_exact_match", "eval_float_exact_match"}:
        return "gold" in kwargs
    if func == "eval_structured_object_exact_match":
        return "gold" in kwargs
    if func == "eval_conjunction":
        return bool(kwargs.get("eval_func_list"))
    # Unknown / other objective funcs: require non-empty answer
    return answer is not None and str(answer).strip() != ""


def track_single(
    explored: dict[str, Any],
    *,
    evaluators_prompt: str,
    template: str,
    chat_fn: Callable[..., str],
    model_name: str,
) -> dict[str, Any]:
    prompt = fill_prompt_template(
        template,
        {
            "evaluator": evaluators_prompt,
            "question": explored["question"],
            "answer": explored["answer"],
        },
    )
    response = chat_fn(prompt=prompt, prompt_name="tracker_single")
    parsed = parse_tracker(response)
    tags = list(explored.get("tags") or [])
    if parsed["tag"] not in tags:
        tags.append(parsed["tag"])
    example = {
        "uuid": str(uuid.uuid4()),
        "question": parsed["question"],
        "answer_format": parsed["answer_format"],
        "tags": tags,
        "anchor_pdf": list(explored.get("anchor_pdf") or []),
        "reference_pdf": [],
        "conference": list(explored.get("conference") or []),
        "evaluator": parsed["evaluator"],
        "annotator": model_name,
        "context": explored.get("context") or "",
        "answer": parsed["answer"],
        "mode": explored.get("mode"),
        "explore_func": explored.get("explore_func"),
    }
    if not soft_validate_answer(example):
        raise ParseError("Tracked answer failed soft gold validation")
    return example


def track_retrieval(explored: dict[str, Any], *, model_name: str) -> dict[str, Any]:
    question = explored["question"]
    title = explored["answer"]
    return {
        "uuid": str(uuid.uuid4()),
        "question": question,
        "answer_format": "You answer should be a Python string, the title of the paper.",
        "tags": ["retrieval", "objective", "metadata"],
        "anchor_pdf": list(explored.get("anchor_pdf") or []),
        "reference_pdf": [],
        "conference": list(explored.get("conference") or []),
        "evaluator": {
            "eval_func": "eval_paper_relevance_with_reference_answer",
            "eval_kwargs": {
                "question": question,
                "reference_answer": title,
            },
        },
        "annotator": model_name,
        "context": "",
        "answer": title,
        "mode": "retrieval",
        "explore_func": "retrieval",
    }


def merge_multiple(
    single_a: dict[str, Any],
    single_b: dict[str, Any],
    *,
    papers_by_id: dict[str, dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    titles = []
    for example in (single_a, single_b):
        pid = example["anchor_pdf"][0]
        titles.append(str(papers_by_id[pid]["title"]))

    questions = ""
    answer_formats = (
        "You answer should be a Python list of 2 elements, each element is the "
        "answer of the corresponding question. "
    )
    tags: list[str] = []
    answers = []
    eval_funcs = []
    eval_kwargs_list = []
    for i, example in enumerate((single_a, single_b)):
        q = example["question"]
        questions += f'In the paper "{titles[i]}", {q[:1].lower()}{q[1:]} '
        af = example["answer_format"]
        answer_formats += f"For question {i + 1}, {af[:1].lower()}{af[1:]} "
        tags.extend(example.get("tags") or [])
        answers.append(example["answer"])
        eval_funcs.append(example["evaluator"]["eval_func"])
        eval_kwargs_list.append(example["evaluator"]["eval_kwargs"])

    tags = list(dict.fromkeys(tags))
    if "single" in tags:
        tags.remove("single")
    if "multiple" not in tags:
        tags.append("multiple")
    if "objective" in tags and "subjective" in tags:
        tags.remove("objective")

    return {
        "uuid": str(uuid.uuid4()),
        "question": questions.strip(),
        "answer_format": answer_formats.strip(),
        "tags": tags,
        "anchor_pdf": [single_a["anchor_pdf"][0], single_b["anchor_pdf"][0]],
        "reference_pdf": [],
        "conference": [],
        "evaluator": {
            "eval_func": "eval_conjunction",
            "eval_kwargs": {
                "eval_func_list": eval_funcs,
                "eval_kwargs_list": eval_kwargs_list,
            },
        },
        "annotator": model_name,
        "context": "",
        "answer": answers,
        "mode": "multiple",
        "explore_func": "merge_single",
        "from": [single_a["uuid"], single_b["uuid"]],
    }
