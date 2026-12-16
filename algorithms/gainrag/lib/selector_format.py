"""Convert gain signals to selector KD rows (repo ``data/data2selector.py``)."""

from __future__ import annotations

from typing import Any

from lib.gain import transform_gain_label
from lib.prompts import SELECTOR_PROMPT, passage_text_for_selector


def to_selector_record(item: dict[str, Any]) -> dict[str, Any]:
    passages = list(item.get("passages") or [])
    if not passages:
        raise ValueError("Item has no passages for selector conversion")
    sorted_passages = sorted(passages, key=lambda row: float(row["PPL_CD"]))
    texts = [
        passage_text_for_selector(str(p.get("title", "")), str(p.get("text", "")))
        for p in sorted_passages
    ]
    scores = [transform_gain_label(float(p["PPL_CD"])) for p in sorted_passages]
    return {
        "query": item["question"],
        "pos": texts[0:1],
        "neg": texts[1:],
        "pos_scores": scores[0:1],
        "neg_scores": scores[1:],
        "prompt": SELECTOR_PROMPT,
    }
