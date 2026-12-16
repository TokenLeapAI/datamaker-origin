"""Explorer stage: synthesize natural-language QA from paper contexts."""

from __future__ import annotations

import random
from typing import Any, Callable

from lib.io_utils import fill_prompt_template
from lib.parse import ParseError, parse_explorer_retrieval, parse_explorer_single

DESCRIPTION = {
    "single_text": (
        "You will be given an AI research paper, and your task is to generate a "
        "question based on the content of the section in MARKDOWN format."
    ),
    "single_table": (
        "You will be given an AI research paper, and your task is to generate a "
        "question based on the content of the table in HTML format and the caption "
        "of the table."
    ),
    "single_formula": (
        "You will be given an AI research paper, and your task is to generate a "
        "question based on the content of the formula in MARKDOWN format."
    ),
}

HINT = {
    "single_text": "",
    "single_table": "- Try not to include the word `table` in your question.",
    "single_formula": (
        "- Try to indicate the formula in the question by providing indexes, "
        "e.g. formula (1)."
    ),
}

COMPREHENSIVE_HINT_EXTRA = (
    "\n- Try to add qualifiers to make sure the respondents can directly locate "
    "the paper, but avoid directly providing the title. e.g. \"In the paper that "
    "introduces ReACT ...\", \"In transformer, what's ...\"."
)


def _section_partitions(paper: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    for section in paper.get("sections") or []:
        title = str(section.get("title") or "").strip()
        text = str(section.get("text") or "").strip()
        blob = f"{title}\n{text}".strip()
        if len(blob) >= 40:
            parts.append(blob)
    return parts


def _build_single_context(
    paper: dict[str, Any],
    explore_func: str,
    rng: random.Random,
) -> tuple[str, str, list[str]]:
    if explore_func == "random":
        choices = ["single_text", "single_table", "single_formula"]
        available = []
        if _section_partitions(paper):
            available.append("single_text")
        if paper.get("tables"):
            available.append("single_table")
        if paper.get("formulas"):
            available.append("single_formula")
        explore_func = rng.choice(available or choices)

    if explore_func == "single_text":
        parts = _section_partitions(paper)
        if not parts:
            raise ValueError("No section text for single_text explore")
        content = rng.choice(parts)
        context = (
            "The content of the section is as follows:\n```markdown\n"
            f"{content}\n```"
        )
        return explore_func, context, content

    if explore_func == "single_table":
        tables = paper.get("tables") or []
        if not tables:
            raise ValueError("No table data for single_table explore")
        table = rng.choice(tables)
        caption = str(table.get("caption") or "")
        html = str(table.get("html") or "")
        context = (
            "The caption of the table is as follows:\n```txt\n"
            f"{caption}\n```\n"
            "The content of the table is as follows:\n```html\n"
            f"{html}\n```"
        )
        return explore_func, context, f"{caption}\n{html}"

    if explore_func == "single_formula":
        formulas = paper.get("formulas") or []
        if not formulas:
            raise ValueError("No formula data for single_formula explore")
        index = rng.randrange(len(formulas))
        formula = str(formulas[index].get("equation_text") or "")
        context = (
            f"The formula ({index + 1}) is as follows:\n```markdown\n"
            f"{formula}\n```"
        )
        return explore_func, context, formula

    raise ValueError(f"Unsupported explore_func: {explore_func}")


def conference_tag(paper: dict[str, Any]) -> str:
    return f"{str(paper.get('conference') or '').lower()}{paper.get('year') or ''}"


def explore_single_or_comprehensive(
    paper: dict[str, Any],
    *,
    mode: str,
    explore_func: str,
    template: str,
    chat_fn: Callable[..., str],
    rng: random.Random,
) -> dict[str, Any]:
    func_name, context_block, raw_context = _build_single_context(
        paper, explore_func, rng
    )
    hint = HINT[func_name]
    if mode == "comprehensive":
        hint = hint + COMPREHENSIVE_HINT_EXTRA
        context_block = (
            context_block
            + "\nThe title of the paper is as follows:\n```txt\n"
            + str(paper["title"])
            + "\n```\nThe abstract of the paper is as follows:\n```markdown\n"
            + str(paper["abstract"])
            + "\n```\n"
        )
    prompt = fill_prompt_template(
        template,
        {
            "description": DESCRIPTION[func_name],
            "hint": hint,
            "context": context_block,
        },
    )
    response = chat_fn(prompt=prompt, prompt_name=f"explorer_{mode}")
    question, answer, steps = parse_explorer_single(response)
    element = {
        "single_text": "text",
        "single_table": "table",
        "single_formula": "formula",
    }[func_name]
    tags = [mode if mode != "comprehensive" else "comprehensive", element]
    if mode == "single":
        tags[0] = "single"
    return {
        "question": question,
        "answer": answer,
        "reasoning_steps": steps,
        "context": raw_context,
        "tags": tags,
        "anchor_pdf": [paper["uuid"]],
        "conference": [conference_tag(paper)] if mode == "comprehensive" else [],
        "mode": mode,
        "explore_func": func_name,
        "raw_response": response,
    }


def explore_retrieval(
    paper: dict[str, Any],
    *,
    template: str,
    chat_fn: Callable[..., str],
) -> dict[str, Any]:
    prompt = fill_prompt_template(
        template,
        {
            "title": str(paper["title"]),
            "abstract": str(paper["abstract"]),
        },
    )
    response = chat_fn(prompt=prompt, prompt_name="explorer_retrieval")
    question = parse_explorer_retrieval(response)
    bad_markers = (
        "your question here",
        "pose a question",
        "[title]",
    )
    if any(marker in question.lower() for marker in bad_markers):
        raise ParseError(f"Retrieval question looks like a placeholder: {question!r}")
    if str(paper["title"]).lower() in question.lower():
        raise ParseError("Retrieval question must not include the paper title")
    return {
        "question": question,
        "answer": str(paper["title"]),
        "reasoning_steps": [],
        "context": "",
        "tags": ["retrieval", "metadata"],
        "anchor_pdf": [paper["uuid"]],
        "conference": [conference_tag(paper)],
        "mode": "retrieval",
        "explore_func": "retrieval",
        "raw_response": response,
    }


def try_explore(
    papers: list[dict[str, Any]],
    *,
    mode: str,
    explore_func: str,
    single_template: str,
    retrieval_template: str,
    chat_fn: Callable[..., str],
    rng: random.Random,
    attempts: int,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for _ in range(attempts):
        paper = rng.choice(papers)
        try:
            if mode == "retrieval":
                return explore_retrieval(
                    paper, template=retrieval_template, chat_fn=chat_fn
                )
            if mode in {"single", "comprehensive"}:
                return explore_single_or_comprehensive(
                    paper,
                    mode=mode,
                    explore_func=explore_func,
                    template=single_template,
                    chat_fn=chat_fn,
                    rng=rng,
                )
            raise ValueError(f"Explorer does not handle mode={mode}")
        except (ParseError, ValueError, KeyError) as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Explorer failed after {attempts} attempts: {last_error}")
