
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class FilterResult:
    text: str
    should_filter: bool
    metadata: dict

def blocklist_escalate(text: str, block_words: list[str], word_count_threshold: int) -> FilterResult:
    """Upstream BlocklistFilter: escalate (should_filter=True means escalate) when enough keywords hit."""
    lowered=text.lower()
    occurring=[]
    exceeded=False
    for word in block_words:
        if word.lower() in lowered:
            occurring.append(word)
            if len(occurring) >= word_count_threshold:
                exceeded=True
                break
    return FilterResult(text, exceeded, {"keywords": ", ".join(occurring), "keyword_count": len(occurring)})
