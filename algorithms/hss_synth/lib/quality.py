from __future__ import annotations

READABILITY = [
    "Grammar, Punctuation, and Spelling",
    "Logical Coherence and Fluency",
    "Content Accuracy",
    "Domain Relevance",
]
APPLICABILITY = [
    "Tone and Expression",
    "Genre Focus",
    "Vocabulary Richness",
    "Knowledge Depth and Breadth",
]
HUMAN_TOUCH = [
    "Literary Diversity",
    "Theme Exploration Depth",
    "Humanities Creativity",
    "Emotional Expression",
]


def score_of(quality: dict, name: str) -> float | None:
    item = quality.get(name)
    if isinstance(item, dict):
        value = item.get("score")
    else:
        value = item
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def weighted_score(quality: dict) -> float:
    scores = {name: score_of(quality, name) for name in READABILITY + APPLICABILITY + HUMAN_TOUCH}
    if any(scores[name] is None for name in scores):
        return -1
    if any(scores[name] <= 2 for name in READABILITY):
        return 0
    return (
        0.5 * sum(scores[name] for name in READABILITY)
        + 1.0 * sum(scores[name] for name in APPLICABILITY)
        + 1.5 * sum(scores[name] for name in HUMAN_TOUCH)
    )


def passes_seed(quality: dict, min_weighted: float) -> tuple[bool, str]:
    for name in READABILITY:
        value = score_of(quality, name)
        if value is None or value < 5:
            return False, f"readability:{name}"
    for name in APPLICABILITY:
        value = score_of(quality, name)
        if value is None or value < 4:
            return False, f"applicability:{name}"
    for name in HUMAN_TOUCH:
        value = score_of(quality, name)
        if value is None or value < 3:
            return False, f"human_touch:{name}"
    score = weighted_score(quality)
    if score < min_weighted:
        return False, f"weighted:{score}"
    return True, "ok"
