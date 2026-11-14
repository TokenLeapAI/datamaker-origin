"""Build RAFT {Q, A, D} triplets: distractors, oracle probability P, instruction."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBundle:
    docs: list[str]
    oracle_included: bool


def select_context_docs(
    *,
    chunks: list[str],
    chunk_id: int,
    num_distract: int,
    oracle_probability: float,
    rng: random.Random,
) -> ContextBundle:
    """Mirror ``generate_question_cot_answer`` distractor + oracle logic from raft.py."""
    if chunk_id < 0 or chunk_id >= len(chunks):
        raise ValueError(f"chunk_id {chunk_id} out of range for {len(chunks)} chunks")
    if num_distract < 0:
        raise ValueError("num_distract must be >= 0")
    if not 0.0 <= oracle_probability <= 1.0:
        raise ValueError("oracle_probability must be in [0.0, 1.0]")

    oracle = chunks[chunk_id]
    indices = [i for i in range(len(chunks)) if i != chunk_id]
    if num_distract > len(indices):
        raise ValueError(
            f"Need at least {num_distract} distractor chunks; have {len(indices)} "
            f"(total chunks={len(chunks)}). Lower distractors or add more text."
        )

    docs = [oracle]
    if num_distract > 0:
        for j in rng.sample(indices, num_distract):
            docs.append(chunks[j])

    oracle_included = rng.random() < oracle_probability
    if not oracle_included:
        if not indices:
            raise ValueError("Cannot exclude oracle without other chunks available")
        docs[0] = chunks[rng.choice(indices)]

    rng.shuffle(docs)
    return ContextBundle(docs=docs, oracle_included=oracle_included)


def build_context_field(docs: list[str]) -> dict:
    """HF-style context dict used by source raft.py."""
    n = len(docs)
    return {
        "title": [["placeholder_title"] * n],
        "sentences": [list(docs)],
    }


def build_instruction(docs: list[str], question: str) -> str:
    """Concatenate shuffled docs + question (source raft.py instruction format)."""
    context = ""
    for doc in docs:
        context += " " + str(doc) + " \n"
    context += question
    return context


def new_triplet_id() -> str:
    return str(uuid.uuid4())
