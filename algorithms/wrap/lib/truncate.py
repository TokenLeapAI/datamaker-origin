"""Truncate web documents to the WRAP rephrase length budget."""

from __future__ import annotations


def whitespace_token_count(text: str) -> int:
    return len(text.split())


def truncate_to_max_tokens(text: str, *, max_tokens: int) -> str:
    """Approximate the paper's 300-token cap with whitespace tokens.

    The paper uses model tokens; this stand-in keeps dependencies stdlib-only.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text.strip()
    return " ".join(tokens[:max_tokens]).strip()
