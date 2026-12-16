"""Pass-rate scoring and high-potential sample selection."""

from __future__ import annotations

import logging
from typing import Any, Callable

from lib.gsm8k_eval import answers_equal

logger = logging.getLogger(__name__)


def score_sample(
    *,
    sample: dict[str, Any],
    output_instruction: str,
    scoring_samples: int,
    chat_fn: Callable[[str], str],
) -> dict[str, Any]:
    prompt = f"{sample['input']}{output_instruction}"
    correct = 0
    predictions: list[str] = []
    for _ in range(scoring_samples):
        pred = chat_fn(prompt)
        predictions.append(pred)
        if answers_equal(pred, sample["output"]):
            correct += 1
    pass_rate = correct / scoring_samples
    out = dict(sample)
    out["pass_rate"] = pass_rate
    out["score_correct"] = correct
    out["score_total"] = scoring_samples
    out["score_predictions"] = predictions
    return out


def select_high_potential(
    scored: list[dict[str, Any]],
    *,
    num_selected: int,
) -> tuple[list[dict[str, Any]], str]:
    """Select up to M samples with the lowest positive pass rates.

    Paper / source: learnable buffer is ``0 < score < 1``, then sorted by
    ascending score. If the learnable pool is too small for a quick run, fill
    remaining slots with samples closest to pass_rate 0.5.
    """
    learnable = [s for s in scored if 0.0 < float(s["pass_rate"]) < 1.0]
    learnable.sort(key=lambda s: float(s["pass_rate"]))

    note = "selected_from_learnable"
    selected = learnable[:num_selected]
    if len(selected) < num_selected:
        remaining = [s for s in scored if s not in selected]
        remaining.sort(key=lambda s: abs(float(s["pass_rate"]) - 0.5))
        need = num_selected - len(selected)
        selected.extend(remaining[:need])
        note = (
            f"learnable_only={len(learnable)}; filled_with_closest_to_0.5 "
            f"to reach {len(selected)}"
        )
        logger.warning(
            "Learnable pool size %d < num_selected %d; %s",
            len(learnable),
            num_selected,
            note,
        )

    for rank, sample in enumerate(selected, start=1):
        sample["selected_rank"] = rank
    return selected, note
