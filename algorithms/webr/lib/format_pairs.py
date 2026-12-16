"""Combine WI/WR pools and format chat-style IT pairs (repo ``post_process``)."""

from __future__ import annotations

import random
from typing import Any


def _strip_improved_answer_prefix(response: str) -> str:
    """Repo: if response mentions 'improved answer', drop first paragraph."""
    if "improved answer" not in response.lower():
        return response.strip()
    parts = response.split("\n\n")
    if len(parts) <= 1:
        return response.strip("-").strip("\n").strip()
    return "\n\n".join(parts[1:]).strip("-").strip("\n").strip()


def merge_wi_wr(
    wi_docs: list[dict[str, Any]],
    wr_docs: list[dict[str, Any]],
    *,
    save_num: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Take ~2/3 WI and ~1/3 WR with disjoint webpages, capped at ``save_num``."""
    wi = list(wi_docs)
    wr = list(wr_docs)
    rng.shuffle(wi)
    rng.shuffle(wr)

    wi_budget = (save_num // 3) * 2
    wr_budget = save_num // 3
    if wi_budget + wr_budget == 0:
        wi_budget = save_num
        wr_budget = 0

    selected_wi = wi[:wi_budget]
    web_set = {d.get("webpage") for d in selected_wi}

    selected_wr: list[dict[str, Any]] = []
    for doc in wr:
        page = doc.get("webpage")
        if page in web_set:
            continue
        selected_wr.append(doc)
        web_set.add(page)
        if len(selected_wr) >= wr_budget:
            break

    # If budgets exceed tiny pools, keep all available under save_num.
    combined = selected_wi + selected_wr
    if len(combined) < save_num:
        # Fill remaining slots preferentially from leftover WI then WR.
        leftover = [d for d in wi if d not in selected_wi] + [
            d for d in wr if d not in selected_wr
        ]
        for doc in leftover:
            if len(combined) >= save_num:
                break
            page = doc.get("webpage")
            if page in web_set and doc in wr:
                continue
            combined.append(doc)
            web_set.add(page)

    return combined[:save_num]


def format_it_record(
    doc: dict[str, Any],
    *,
    index: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build chat messages matching repo ``post_process.py``."""
    category = str(doc.get("category", ""))
    request = str(doc.get("request", "")).strip()
    response = str(doc.get("response", "")).strip()
    webpage = str(doc.get("webpage", "")).strip()

    if category.startswith("WI"):
        if rng.random() > 0.5:
            user_content = f"{request}\n\n{webpage}"
        else:
            user_content = f"{webpage}\n\n{request}"
        assistant = response
    else:
        user_content = request
        assistant = _strip_improved_answer_prefix(response)

    prompt_id = f"web_data_{index}"
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant},
    ]
    return {
        "prompt_id": prompt_id,
        "instruction": user_content,
        "response": assistant,
        "category": category,
        "messages": messages,
        "author": doc.get("author"),
        "webpage": webpage,
        "webpage_id": doc.get("id"),
        "rollout_response": doc.get("rollout_response"),
        "model": doc.get("model"),
        "generated_at": doc.get("generated_at"),
    }
