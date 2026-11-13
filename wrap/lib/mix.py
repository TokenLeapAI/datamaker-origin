"""Build a real+synthetic WRAP pretraining mixture (1:1 by default)."""

from __future__ import annotations

from typing import Any


def build_mixture(
    *,
    real_docs: list[dict],
    synthetic_docs: list[dict],
    real_ratio: float,
    synthetic_ratio: float,
) -> list[dict[str, Any]]:
    """Approximate the paper's 1:1 real/synthetic mix by document counts.

    Keeps all synthetic docs, then takes enough real docs so that
    real_count / total ≈ real_ratio when possible.
    """
    if not synthetic_docs:
        raise ValueError("Cannot build mixture without synthetic documents")
    if real_ratio < 0 or synthetic_ratio < 0:
        raise ValueError("Mix ratios must be non-negative")
    if abs((real_ratio + synthetic_ratio) - 1.0) > 1e-6:
        raise ValueError("real_ratio + synthetic_ratio must equal 1.0")
    if synthetic_ratio == 0:
        raise ValueError("synthetic_ratio must be > 0 for WRAP mixture")

    syn_n = len(synthetic_docs)
    target_total = max(syn_n, int(round(syn_n / synthetic_ratio)))
    target_real = max(0, target_total - syn_n)
    if target_real > len(real_docs):
        target_real = len(real_docs)

    mixture: list[dict[str, Any]] = []
    for doc in real_docs[:target_real]:
        mixture.append(
            {
                "id": f"real_{doc['id']}",
                "text": doc["text"],
                "source_type": "real",
                "source_id": doc["id"],
            }
        )
    for doc in synthetic_docs:
        entry: dict[str, Any] = {
            "id": doc.get("id", "synthetic"),
            "text": doc["text"],
            "source_type": "synthetic",
        }
        if "style" in doc:
            entry["style"] = doc["style"]
        if "source_id" in doc:
            entry["source_id"] = doc["source_id"]
        mixture.append(entry)
    return mixture
