"""Candidate retrieval heuristics (citation count + abstract presence)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalStats:
    input_count: int
    kept: int
    dropped_citations: int
    dropped_no_abstract: int


def filter_candidates(
    candidates: list[dict],
    *,
    max_citations: int,
) -> tuple[list[dict], RetrievalStats]:
    """Keep pairs whose policy cites ≤ max_citations and has a non-empty abstract.

    Empty abstract mimics SciSciNet miss (paper Section 3.2).
    """
    kept: list[dict] = []
    dropped_citations = 0
    dropped_no_abstract = 0
    for cand in candidates:
        if int(cand["cited_paper_count"]) > max_citations:
            dropped_citations += 1
            continue
        if not str(cand.get("paper_abstract") or "").strip():
            dropped_no_abstract += 1
            continue
        kept.append(cand)
    stats = RetrievalStats(
        input_count=len(candidates),
        kept=len(kept),
        dropped_citations=dropped_citations,
        dropped_no_abstract=dropped_no_abstract,
    )
    return kept, stats
