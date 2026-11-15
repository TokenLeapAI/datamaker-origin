"""Hard topic switch splicing (paper generate/build_dataset.py)."""

from __future__ import annotations

import copy
import random
from typing import Any


def apply_hard_topic_switch(
    dialogues: list[dict[str, Any]],
    *,
    switch_ratio: float,
    num_turns: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """
    Pair a fraction of dialogues and splice at a random mid turn.
    Each pair yields two spliced conversations (A→B and B→A).
    Non-switched dialogues are kept as-is with switch_turn=-1.
    """
    if switch_ratio <= 0.0 or len(dialogues) < 2 or num_turns < 3:
        out = []
        for dialogue in dialogues:
            cloned = copy.deepcopy(dialogue)
            cloned["switch_turn"] = -1
            out.append(cloned)
        return out

    indices = list(range(len(dialogues)))
    rng.shuffle(indices)
    num_to_switch = int(len(dialogues) * switch_ratio)
    num_to_switch -= num_to_switch % 2
    switch_indices = indices[:num_to_switch]
    keep_indices = indices[num_to_switch:]

    result: list[dict[str, Any]] = []
    for idx in keep_indices:
        cloned = copy.deepcopy(dialogues[idx])
        cloned["switch_turn"] = -1
        result.append(cloned)

    pairs = [
        (switch_indices[i], switch_indices[i + 1])
        for i in range(0, len(switch_indices), 2)
    ]
    for idx_a, idx_b in pairs:
        switch_turn = rng.randint(2, num_turns - 1)
        result.append(_splice(dialogues[idx_a], dialogues[idx_b], switch_turn))
        result.append(_splice(dialogues[idx_b], dialogues[idx_a], switch_turn))
    return result


def _splice(front: dict[str, Any], back: dict[str, Any], switch_turn: int) -> dict[str, Any]:
    """Use front turns 1..K and back turns K+1..T."""
    front_turns = front["turns"][:switch_turn]
    back_turns = back["turns"][switch_turn:]
    merged_turns = copy.deepcopy(front_turns) + copy.deepcopy(back_turns)
    # Rebuild messages from turns.
    messages: list[dict[str, str]] = []
    for turn in merged_turns:
        messages.append({"role": "user", "content": turn["query"]})
        messages.append({"role": "assistant", "content": turn["response"]})
    # Renumber turn ids.
    for i, turn in enumerate(merged_turns, start=1):
        turn["turn"] = i
    return {
        "dialogue_id": f"{front['dialogue_id']}__{back['dialogue_id']}__sw{switch_turn}",
        "cluster_idx": front.get("cluster_idx"),
        "cluster_idx_b": back.get("cluster_idx"),
        "messages": messages,
        "turns": merged_turns,
        "ctxs": copy.deepcopy(front.get("ctxs", [])) + copy.deepcopy(back.get("ctxs", [])),
        "switch_turn": switch_turn,
        "model": front.get("model"),
        "generated_at": front.get("generated_at"),
    }
