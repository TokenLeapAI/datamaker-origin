"""Mix Active Reading synthetics with a small pretraining-replay pool."""

from __future__ import annotations

from typing import Any


def target_replay_count(
    *,
    synthetic_count: int,
    replay_pool_size: int,
    replay_mix_ratio: float,
) -> int:
    """How many replay docs to include for an approximate ratio by count."""
    if replay_mix_ratio == 0 or replay_pool_size == 0 or synthetic_count == 0:
        return 0
    # replay / total = r  =>  replay = r/(1-r) * syn
    target = int(round(synthetic_count * replay_mix_ratio / (1.0 - replay_mix_ratio)))
    target = max(0, min(target, replay_pool_size))
    # Ensure at least 1 replay when ratio > 0 and pool non-empty (minimal-run visibility)
    if target == 0 and replay_mix_ratio > 0:
        target = 1
    return target


def build_mixture(
    *,
    synthetic_docs: list[dict],
    replay_docs: list[dict],
    replay_mix_ratio: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Approximate Appendix A 10% pretraining mix by document counts.

    Keeps all synthetic docs, then takes enough replay docs so that
    replay_count / total ≈ replay_mix_ratio when possible.

    Returns (mixture_rows, mix_stats).
    """
    if replay_mix_ratio < 0 or replay_mix_ratio >= 1:
        raise ValueError("replay_mix_ratio must be in [0, 1)")
    if not synthetic_docs:
        raise ValueError("Cannot build mixture without synthetic documents")

    mixture: list[dict[str, Any]] = []
    for doc in synthetic_docs:
        entry: dict[str, Any] = {
            "id": doc.get("id", "ar"),
            "text": doc["text"],
            "source_type": "active_reading",
        }
        if "source_id" in doc:
            entry["source_id"] = doc["source_id"]
        if "strategy_index" in doc:
            entry["strategy_index"] = doc["strategy_index"]
        mixture.append(entry)

    syn_n = len(synthetic_docs)
    replay_pool = len(replay_docs)
    if replay_mix_ratio == 0 or not replay_docs:
        stats = {
            "synthetic_count": syn_n,
            "replay_pool": replay_pool,
            "replay_mix_ratio": replay_mix_ratio,
            "target_replay": 0,
            "replay_included": 0,
            "mixture_total": len(mixture),
            "actual_replay_ratio": 0.0,
            "skipped_reason": (
                "replay_mix_ratio=0"
                if replay_mix_ratio == 0
                else "empty_replay_pool"
            ),
        }
        return mixture, stats

    target_replay = target_replay_count(
        synthetic_count=syn_n,
        replay_pool_size=replay_pool,
        replay_mix_ratio=replay_mix_ratio,
    )

    for doc in replay_docs[:target_replay]:
        mixture.append(
            {
                "id": f"replay_{doc['id']}",
                "text": doc["text"],
                "source_type": "replay",
                "source_id": doc["id"],
            }
        )

    replay_included = target_replay
    total = len(mixture)
    stats = {
        "synthetic_count": syn_n,
        "replay_pool": replay_pool,
        "replay_mix_ratio": replay_mix_ratio,
        "target_replay": target_replay,
        "replay_included": replay_included,
        "mixture_total": total,
        "actual_replay_ratio": (replay_included / total) if total else 0.0,
        "skipped_reason": None,
    }
    return mixture, stats
