"""Diverse QA generation from Appendix B prompt pool."""

from __future__ import annotations

import random
from typing import Any, Callable

from lib.chunk import HierarchicalDocument
from lib.config import DIVERSE_PROMPT_NAMES
from lib.io_utils import fill_prompt_template
from lib.parse_qa import parse_qa_response


ChatFn = Callable[[str, str], str]


def generate_diverse_qas(
    doc: HierarchicalDocument,
    *,
    n_questions: int,
    prompt_templates: dict[str, str],
    chat: ChatFn,
    rng: random.Random,
    on_item: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    smalls = [s for m in doc.medium_chunks for s in m.small_chunks]
    if not smalls:
        raise ValueError(f"Document {doc.doc_id} has no small chunks for diverse QA")

    results: list[dict[str, Any]] = []
    successes = 0
    failures = 0
    for i in range(1, n_questions + 1):
        small = rng.choice(smalls)
        prompt_name = rng.choice(list(DIVERSE_PROMPT_NAMES))
        context = small.summary or small.text
        try:
            prompt = fill_prompt_template(prompt_templates[prompt_name], context=context)
            if on_item:
                on_item(f"diverse i={i} prompt={prompt_name}")
            raw = chat(prompt, prompt_name)
            question, answer = parse_qa_response(raw)
            results.append(
                {
                    "question": question,
                    "answer": answer,
                    "qa_type": "diverse",
                    "chunk_level": "small",
                    "prompt_name": prompt_name,
                }
            )
            successes += 1
        except Exception as exc:
            failures += 1
            if on_item:
                on_item(f"diverse FAILED i={i}: {exc}")
    return results, successes, failures
