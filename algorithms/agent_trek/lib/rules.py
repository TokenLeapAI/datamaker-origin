from __future__ import annotations

KEYWORDS = {
    "click", "button", "menu", "login", "sign", "navigate", "open", "select",
    "type", "enter", "submit", "scroll", "tab", "link", "page", "website",
    "browser", "form", "settings", "account", "download", "upload", "search",
    "how", "step", "tutorial", "guide", "instructions",
}


def word_count(text: str) -> int:
    return len([t for t in text.split() if t])


def keyword_hits(text: str) -> int:
    toks = set(t.strip(".,:;!?()[]{}\"'").lower() for t in text.split())
    return sum(1 for k in KEYWORDS if k in toks)


def rule_keep(text: str, *, min_words: int, max_words: int, min_keyword_hits: int) -> tuple[bool, str]:
    n = word_count(text)
    if n < min_words:
        return False, f"too_short:{n}"
    if n > max_words:
        return False, f"too_long:{n}"
    hits = keyword_hits(text)
    if hits < min_keyword_hits:
        return False, f"few_keywords:{hits}"
    return True, f"ok:words={n},keywords={hits}"
