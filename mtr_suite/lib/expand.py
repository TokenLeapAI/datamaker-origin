"""Expand multi-turn dialogues into per-turn retrieval samples."""

from __future__ import annotations

from typing import Any


def expand_dialogues_to_samples(dialogues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for dialogue in dialogues:
        dialogue_id = dialogue["dialogue_id"]
        for turn in dialogue["turns"]:
            t = int(turn["turn"])
            # messages for sample = first 2*t messages (history through this turn's answer)
            messages = dialogue["messages"][: t * 2]
            sample = {
                "sample_id": f"{dialogue_id}::t{t}",
                "dialogue_id": dialogue_id,
                "turn": t,
                "messages": messages,
                "ground_truth_document_idx": turn["ground_truth_document_idx"],
                "ground_truth_text": turn["ground_truth_text"],
                "ctxs": dialogue.get("ctxs", []),
                "switch_turn": dialogue.get("switch_turn", -1),
                "model": dialogue.get("model"),
                "generated_at": dialogue.get("generated_at"),
            }
            samples.append(sample)
    return samples
