"""RetrICL in-context set construction and prompt assembly (Algorithm 1)."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lib.retrieve import RetrievedDoc


@dataclass(frozen=True)
class RetrICLExample:
    """One RetrICL demo: retrieved document paired with seed covariate."""

    seed_id: str
    seed_text: str
    label: str
    corpus_id: str
    retrieved_text: str
    score: float
    rank: int


@dataclass(frozen=True)
class SynthesisJob:
    """One task-inversion generation target."""

    seed_id: str
    seed_text: str
    label: str
    label_verbalization: str
    corpus_id: str
    retrieved_text: str
    score: float
    rank: int


def build_retricl_examples(
    *,
    seed_id: str,
    seed_text: str,
    label: str,
    filtered: list[RetrievedDoc],
) -> list[RetrICLExample]:
    """Algorithm 1: add (r_k, x) when similarity already filtered into Γ_K."""
    return [
        RetrICLExample(
            seed_id=seed_id,
            seed_text=seed_text,
            label=label,
            corpus_id=doc.corpus_id,
            retrieved_text=doc.text,
            score=doc.score,
            rank=doc.rank,
        )
        for doc in filtered
    ]


def build_synthesis_jobs(
    *,
    seed_id: str,
    seed_text: str,
    label: str,
    label_verbalization: str,
    filtered: list[RetrievedDoc],
) -> list[SynthesisJob]:
    return [
        SynthesisJob(
            seed_id=seed_id,
            seed_text=seed_text,
            label=label,
            label_verbalization=label_verbalization,
            corpus_id=doc.corpus_id,
            retrieved_text=doc.text,
            score=doc.score,
            rank=doc.rank,
        )
        for doc in filtered
    ]


def sample_shots(
    pool: list[RetrICLExample],
    *,
    job: SynthesisJob,
    num_shots: int,
    rng: random.Random,
) -> list[RetrICLExample]:
    """
    Sample RetrICL demonstrations for a generation.

    Prefer same-label examples; exclude the (seed, corpus) pair being generated.
    Fall back to any other label if needed.
    """
    if num_shots < 0:
        raise ValueError(f"num_shots must be >= 0, got {num_shots}")
    if num_shots == 0:
        return []

    def eligible(ex: RetrICLExample) -> bool:
        return not (ex.seed_id == job.seed_id and ex.corpus_id == job.corpus_id)

    same_label = [ex for ex in pool if eligible(ex) and ex.label == job.label]
    other = [ex for ex in pool if eligible(ex) and ex.label != job.label]
    candidates = same_label if same_label else other
    if not candidates:
        return []
    if len(candidates) <= num_shots:
        rng.shuffle(candidates)
        return list(candidates)
    return rng.sample(candidates, num_shots)


def format_icl_block(
    shots: list[RetrICLExample],
    *,
    icl_template: str,
    label_verbalizer: dict[str, str],
) -> str:
    blocks: list[str] = []
    for shot in shots:
        verbalization = label_verbalizer[shot.label]
        block = (
            icl_template.replace("{retrieved_context}", shot.retrieved_text)
            .replace("{example_text}", shot.seed_text)
            .replace("{label_verbalization}", verbalization)
        )
        blocks.append(block.strip())
    return "\n\n".join(blocks)


def build_task_inversion_prompt(
    *,
    job: SynthesisJob,
    shots: list[RetrICLExample],
    icl_template: str,
    task_template: str,
    label_verbalizer: dict[str, str],
) -> str:
    icl_block = format_icl_block(
        shots,
        icl_template=icl_template,
        label_verbalizer=label_verbalizer,
    )
    prompt = (
        task_template.replace("{icl_examples}", icl_block)
        .replace("{retrieved_context}", job.retrieved_text)
        .replace("{label_verbalization}", job.label_verbalization)
    )
    # Collapse excess blank lines when zero-shot (empty icl_examples).
    while "\n\n\n" in prompt:
        prompt = prompt.replace("\n\n\n", "\n\n")
    return prompt.strip() + "\n"
