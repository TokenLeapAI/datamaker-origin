"""Heuristic pre-filters for Webscale-RL materials."""

from __future__ import annotations


def token_count(text: str) -> int:
    """Whitespace-split stand-in for the paper's 'tokens' length check."""
    return len(text.split())


def passes_min_tokens(text: str, *, min_tokens: int) -> bool:
    """Paper keeps materials with length > 50 tokens."""
    return token_count(text) > min_tokens
