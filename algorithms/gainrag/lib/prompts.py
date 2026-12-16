"""Prompt builders matching GainRAG ``rag_workflow/prompts.py``."""

from __future__ import annotations

INSTRUCTION_WITHOUT_RETRIEVAL = (
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n"
)

INSTRUCTION_WITH_RETRIEVAL = (
    "{passage}\n\n### Instruction:\n{instruction}\n\n### Input:\n{input}\n"
)

TASK_INSTRUCTIONS: dict[str, str] = {
    "NaturalQA": "Answer the question below concisely in a few words.",
    "TriviaQA": "Answer the question below concisely in a few words.",
    "WebQuestions": "Answer the question below concisely in a few words.",
    "2WikiMultiHopQA": "Answer the question below concisely in a few words.",
    "SQuAD": "Answer the question below concisely in a few words.",
    "HotpotQA": "Answer the question below concisely in a few words.",
}

SELECTOR_PROMPT = (
    "Given a query A and a passage B, determine whether the passage directly "
    "or indirectly contains an answer to the query by providing a prediction "
    "of either 'Yes' or 'No'."
)


def task_instruction(task: str) -> str:
    if task not in TASK_INSTRUCTIONS:
        known = ", ".join(sorted(TASK_INSTRUCTIONS))
        raise ValueError(f"Unknown task '{task}'. Known: {known}")
    return TASK_INSTRUCTIONS[task]


def format_evidence(title: str, text: str) -> str:
    return f"Passage #1  title:{title}\nPassage #1  text:{text}\n\n"


def build_prompt_without_retrieval(question: str, *, task: str) -> str:
    return INSTRUCTION_WITHOUT_RETRIEVAL.format(
        instruction=task_instruction(task),
        input=question,
    )


def build_prompt_with_retrieval(
    question: str,
    *,
    title: str,
    text: str,
    task: str,
) -> str:
    return INSTRUCTION_WITH_RETRIEVAL.format(
        passage=format_evidence(title, text),
        instruction=task_instruction(task),
        input=question,
    )


def passage_text_for_selector(title: str, text: str) -> str:
    return f"{title}\n{text}".strip()
