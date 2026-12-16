"""Length / executive-summary adjustment for long policy documents."""

from __future__ import annotations


def adjust_pair_length(
    candidate: dict,
    *,
    max_policy_pages: int,
) -> list[dict]:
    """Return zero or more adjusted paper–brief pairs from a coarse-pass candidate.

    Short policies (≤ max_policy_pages): one pair with full policy as draft brief.
    Long policies: require executive_summary; emit
      (i) summary + scientific paper
      (ii) summary + remaining_policy_text as scientific proxy (if remaining present)
    Long policies without a summary are discarded (paper Section 3.2).
    """
    pages = int(candidate["policy_page_count"])
    paper_text = str(candidate["paper_full_text"]).strip()
    base = {
        "source_candidate_id": candidate["id"],
        "policy_id": candidate["policy_id"],
        "paper_id": candidate["paper_id"],
        "paper_title": candidate["paper_title"],
        "paper_abstract": candidate["paper_abstract"],
        "coarse_scores": candidate.get("coarse_scores"),
        "coarse_justification": candidate.get("coarse_justification"),
    }

    if pages <= max_policy_pages:
        return [
            {
                **base,
                "id": f"{candidate['id']}__short",
                "pair_kind": "short_policy",
                "paper_text": paper_text,
                "draft_brief": str(candidate["policy_text"]).strip(),
            }
        ]

    summary = candidate.get("executive_summary")
    if not summary:
        return []

    pairs: list[dict] = [
        {
            **base,
            "id": f"{candidate['id']}__summary_paper",
            "pair_kind": "summary_with_paper",
            "paper_text": paper_text,
            "draft_brief": str(summary).strip(),
        }
    ]
    remaining = candidate.get("remaining_policy_text")
    if remaining:
        pairs.append(
            {
                **base,
                "id": f"{candidate['id']}__summary_remaining",
                "pair_kind": "summary_with_remaining",
                "paper_text": str(remaining).strip(),
                "draft_brief": str(summary).strip(),
            }
        )
    return pairs
