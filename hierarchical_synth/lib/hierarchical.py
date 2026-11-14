"""Appendix A Algorithm 1: hierarchical QA generation for a single document."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from lib.chunk import HierarchicalDocument, MediumChunk, SmallChunk
from lib.io_utils import fill_prompt_template
from lib.parse_qa import parse_qa_response


ChatFn = Callable[[str, str], str]


@dataclass
class SelectedContext:
    level: str  # medium | small
    medium: MediumChunk
    small: SmallChunk | None
    is_specific: bool


@dataclass
class SelectState:
    medium_idx: int = 0
    small_idx: int | None = None
    first_iteration: bool = True


def select_context(
    doc: HierarchicalDocument,
    state: SelectState,
    rng: random.Random,
) -> SelectedContext:
    if not doc.medium_chunks:
        raise ValueError(f"Document {doc.doc_id} has no medium chunks")

    if state.first_iteration:
        state.first_iteration = False
        state.medium_idx = rng.randrange(len(doc.medium_chunks))
        state.small_idx = None
        medium = doc.medium_chunks[state.medium_idx]
        return SelectedContext(
            level="medium",
            medium=medium,
            small=None,
            is_specific=False,
        )

    medium = doc.medium_chunks[state.medium_idx]
    if state.small_idx is None:
        if not medium.small_chunks:
            raise ValueError(f"Medium chunk {medium.index} has no small chunks")
        state.small_idx = 0
        small = medium.small_chunks[0]
        return SelectedContext(
            level="small",
            medium=medium,
            small=small,
            is_specific=True,
        )

    choice = rng.choice([0, 1, 2])
    if choice == 0:
        # Exploit current small chunk (deeper content of current small).
        small = medium.small_chunks[state.small_idx]
        return SelectedContext(
            level="small",
            medium=medium,
            small=small,
            is_specific=True,
        )
    if choice == 1:
        # Next small chunk in current medium.
        next_small = min(state.small_idx + 1, len(medium.small_chunks) - 1)
        state.small_idx = next_small
        small = medium.small_chunks[next_small]
        return SelectedContext(
            level="small",
            medium=medium,
            small=small,
            is_specific=True,
        )

    # Next medium chunk.
    state.medium_idx = min(state.medium_idx + 1, len(doc.medium_chunks) - 1)
    state.small_idx = None
    medium = doc.medium_chunks[state.medium_idx]
    return SelectedContext(
        level="medium",
        medium=medium,
        small=None,
        is_specific=False,
    )


def initial_summary_turns(doc: HierarchicalDocument) -> list[dict[str, str]]:
    user = f"{doc.text}\n\nPlease give me a summary of the book"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": doc.full_summary},
    ]


def _context_text(selected: SelectedContext) -> str:
    if selected.small is not None:
        return selected.small.summary or selected.small.text
    return selected.medium.summary or selected.medium.text


def generate_hierarchical_qas(
    doc: HierarchicalDocument,
    *,
    n_questions: int,
    prompt_templates: dict[str, str],
    chat: ChatFn,
    rng: random.Random,
    multi_hop_prob: float,
    on_item: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Return (hierarchical_qas, multi_hop_qas, successes, failures)."""
    hierarchical: list[dict[str, Any]] = []
    multi_hop: list[dict[str, Any]] = []
    successes = 0
    failures = 0
    state = SelectState()

    for i in range(1, n_questions + 1):
        selected = select_context(doc, state, rng)
        try:
            if selected.is_specific:
                prompt_name = "specific_detail"
                prompt = fill_prompt_template(
                    prompt_templates[prompt_name],
                    context=_context_text(selected),
                )
                chunk_level = "small"
            else:
                prompt_name = "hierarchy_aware"
                prompt = fill_prompt_template(
                    prompt_templates[prompt_name],
                    local_summary=_context_text(selected),
                    full_summary=doc.full_summary,
                )
                chunk_level = "medium"
            if on_item:
                on_item(f"hierarchical i={i} prompt={prompt_name} level={chunk_level}")
            raw = chat(prompt, prompt_name)
            question, answer = parse_qa_response(raw)
            hierarchical.append(
                {
                    "question": question,
                    "answer": answer,
                    "qa_type": "hierarchical",
                    "chunk_level": chunk_level,
                    "prompt_name": prompt_name,
                    "medium_index": selected.medium.index,
                    "small_index": None if selected.small is None else selected.small.index,
                }
            )
            successes += 1
        except Exception as exc:
            failures += 1
            if on_item:
                on_item(f"hierarchical FAILED i={i}: {exc}")

        if multi_hop_prob > 0 and rng.random() < multi_hop_prob:
            try:
                mh = generate_multi_hop_qa(
                    doc,
                    prompt_templates=prompt_templates,
                    chat=chat,
                    rng=rng,
                )
                multi_hop.append(mh)
                successes += 1
                if on_item:
                    on_item("multi_hop OK")
            except Exception as exc:
                failures += 1
                if on_item:
                    on_item(f"multi_hop FAILED: {exc}")

    return hierarchical, multi_hop, successes, failures


def generate_multi_hop_qa(
    doc: HierarchicalDocument,
    *,
    prompt_templates: dict[str, str],
    chat: ChatFn,
    rng: random.Random,
) -> dict[str, Any]:
    smalls = [s for m in doc.medium_chunks for s in m.small_chunks]
    if len(smalls) < 2:
        raise ValueError("Need at least 2 small chunks for multi-hop")
    k = min(3, len(smalls))
    chosen = rng.sample(smalls, k=k)
    while len(chosen) < 3:
        chosen.append(chosen[-1])
    texts = [(c.summary or c.text) for c in chosen]
    prompt = fill_prompt_template(
        prompt_templates["multi_hop"],
        selected_chunk_1=texts[0],
        selected_chunk_2=texts[1],
        selected_chunk_3=texts[2],
    )
    raw = chat(prompt, "multi_hop")
    question, answer = parse_qa_response(raw)
    return {
        "question": question,
        "answer": answer,
        "qa_type": "multi_hop",
        "chunk_level": "multi",
        "prompt_name": "multi_hop",
    }
