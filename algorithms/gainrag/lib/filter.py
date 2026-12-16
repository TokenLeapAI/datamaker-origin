"""Filter samples whose best-gain passage fails EM (repo ``data_filter.py``)."""

from __future__ import annotations

from typing import Any


def best_passage(passages: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not passages:
        return None
    return min(passages, key=lambda row: float(row["PPL_CD"]))


def keep_item(item: dict[str, Any]) -> bool:
    """Keep iff the lowest-``PPL_CD`` passage has ``EM_with_retrieval`` truthy."""
    passages = item.get("passages")
    if not isinstance(passages, list) or not passages:
        return False
    silver = best_passage(passages)
    if silver is None:
        return False
    return bool(silver.get("EM_with_retrieval"))


def filter_gain_items(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for item in items:
        if keep_item(item):
            kept.append(item)
        else:
            dropped.append(item)
    return kept, dropped
