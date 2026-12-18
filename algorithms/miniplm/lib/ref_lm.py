from __future__ import annotations

import math
from collections import Counter


def tokenize(text: str) -> list[str]:
    return [t for t in text.lower().split() if t]


def fit_unigram(texts: list[str], unk_logp: float = -10.0) -> dict[str, float]:
    """Whitespace unigram stand-in for the paper's tiny reference LM."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    total = sum(counts.values())
    if total == 0:
        return {"__unk__": unk_logp}
    logp = {tok: math.log(c / total) for tok, c in counts.items()}
    logp["__unk__"] = unk_logp
    return logp


def mean_logprob(text: str, priors: dict[str, float]) -> float:
    toks = tokenize(text)
    if not toks:
        return priors.get("__unk__", -10.0)
    unk = priors.get("__unk__", -10.0)
    return sum(priors.get(t, unk) for t in toks) / len(toks)


def quality_to_logp(score_1_100: float) -> float:
    """Map teacher quality score in [1,100] to a log-prob-like value in (~-5, 0]."""
    s = max(1.0, min(100.0, float(score_1_100)))
    # high quality → closer to 0; low → more negative
    return math.log(s / 100.0 + 1e-6)
