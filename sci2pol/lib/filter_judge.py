"""Assemble coarse / fine filter prompts."""

from __future__ import annotations

from lib.io_utils import fill_prompt_template


def build_coarse_prompt(template: str, *, paper_abstract: str, policy_document: str) -> str:
    return fill_prompt_template(
        template,
        paper_abstract=paper_abstract,
        policy_document=policy_document,
    )


def build_fine_prompt(
    template: str,
    *,
    scientific_article: str,
    policy_document: str,
) -> str:
    return fill_prompt_template(
        template,
        scientific_article=scientific_article,
        policy_document=policy_document,
    )


def coarse_pass(verdict: str) -> bool:
    return verdict == "Yes"


def fine_pass(verdict: str, *, doc_similarity: int, max_doc_similarity: int) -> bool:
    """Pass when centered on the paper and not near-duplicate (stand-in cutoff)."""
    if verdict != "Yes":
        return False
    return int(doc_similarity) <= int(max_doc_similarity)
