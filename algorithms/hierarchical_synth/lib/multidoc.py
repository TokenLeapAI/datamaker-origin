"""Section 3.2 multi-document conversation assembly."""

from __future__ import annotations

import random
from typing import Any


def _qa_to_turns(qa: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": qa["question"]},
        {"role": "assistant", "content": qa["answer"]},
    ]


def _take(pool: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    if n <= 0 or not pool:
        return []
    return pool[: min(n, len(pool))]


def _summary_turns(text: str, full_summary: str) -> list[dict[str, str]]:
    user = f"{text}\n\nPlease give me a summary of the book"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": full_summary},
    ]


def assemble_multidoc_conversation(
    per_doc_records: list[dict[str, Any]],
    *,
    n1: int,
    n2: int,
    n3: int,
    revisit_prob: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Assemble one multi-document conversation following Section 3.2."""
    if not per_doc_records:
        raise ValueError("Need at least one per-doc record to assemble conversations")

    conversations: list[dict[str, str]] = []
    doc_ids: list[str] = []

    remaining_diverse: dict[str, list[dict[str, Any]]] = {}
    remaining_hierarchical: dict[str, list[dict[str, Any]]] = {}
    visited: list[str] = []

    for record in per_doc_records:
        doc_id = record["id"]
        doc_ids.append(doc_id)
        text = record.get("text")
        full_summary = record.get("full_summary")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"per-doc record {doc_id} missing text")
        if not isinstance(full_summary, str) or not full_summary.strip():
            raise ValueError(f"per-doc record {doc_id} missing full_summary")

        hier = list(record.get("hierarchical_qas") or [])
        div = list(record.get("diverse_qas") or [])
        multi = list(record.get("multi_hop_qas") or [])
        div_pool = div + multi

        conversations.extend(_summary_turns(text, full_summary))

        taken_h = _take(hier, n1)
        taken_d = _take(div_pool, n1)
        for qa in taken_h:
            conversations.extend(_qa_to_turns(qa))
        for qa in taken_d:
            conversations.extend(_qa_to_turns(qa))

        remaining_hierarchical[doc_id] = hier[len(taken_h) :]
        remaining_diverse[doc_id] = div_pool[len(taken_d) :]

        if visited and n2 > 0:
            prior_pool: list[dict[str, Any]] = []
            for prev_id in visited:
                prior_pool.extend(remaining_diverse.get(prev_id, []))
            rng.shuffle(prior_pool)
            sampled = prior_pool[: min(n2, len(prior_pool))]
            sampled_questions = {qa["question"] for qa in sampled}
            for prev_id in visited:
                remaining_diverse[prev_id] = [
                    qa
                    for qa in remaining_diverse.get(prev_id, [])
                    if qa["question"] not in sampled_questions
                ]
            for qa in sampled:
                conversations.extend(_qa_to_turns(qa))

        for prev_id in visited:
            if rng.random() < revisit_prob and n3 > 0:
                pool = remaining_hierarchical.get(prev_id, [])
                follow = _take(pool, n3)
                remaining_hierarchical[prev_id] = pool[len(follow) :]
                for qa in follow:
                    conversations.extend(_qa_to_turns(qa))

        visited.append(doc_id)

    return {
        "id": "multidoc__" + "__".join(doc_ids),
        "doc_ids": doc_ids,
        "conversations": conversations,
    }
