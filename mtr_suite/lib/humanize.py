"""Polisher (humanize) validation — paper generate/merge_and_humanize.py."""

from __future__ import annotations

from lib.generate import preview_text
from lib.io_utils import fill_prompt_template

META_KEYWORDS = ("rewrite", "here is", "certainly", "sure,")


def build_humanize_prompt(
    template: str,
    *,
    messages: list[dict],
    turn_idx: int,
) -> str:
    """turn_idx is 0-based user turn index."""
    user_msg_idx = turn_idx * 2
    context_parts: list[str] = []
    for msg in messages[:user_msg_idx]:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        if msg["role"] == "assistant" and len(content) > 300:
            content = content[:300] + "..."
        context_parts.append(f"[{role}]: {content}")
    conversation = "\n".join(context_parts) if context_parts else "(Start of conversation)"
    query = messages[user_msg_idx]["content"]
    return fill_prompt_template(template, CONVERSATION=conversation, QUERY=query)


def accept_humanize_rewrite(*, original: str, rewrite: str) -> str | None:
    """Return cleaned rewrite or None if rejected."""
    cleaned = rewrite.strip()
    if "\n</think>\n\n" in cleaned:
        cleaned = cleaned.split("\n</think>\n\n")[-1].strip()
    # Keep first line only if model added commentary.
    cleaned = cleaned.split("\n")[0].strip().strip('"').strip("'")
    if len(cleaned) < 3:
        return None
    if len(cleaned) > len(original) * 1.3:
        return None
    lower = cleaned.lower()
    if any(kw in lower for kw in META_KEYWORDS):
        return None
    return cleaned


def humanize_preview(original: str, rewrite: str | None) -> str:
    if rewrite is None:
        return f"rejected original={preview_text(original)!r}"
    return f"{preview_text(original)!r} -> {preview_text(rewrite)!r}"
