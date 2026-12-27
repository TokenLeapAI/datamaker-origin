from __future__ import annotations

import re
from collections import Counter

STOP = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "have", "has",
    "had", "not", "but", "they", "their", "them", "into", "than", "then", "also", "about",
    "after", "said", "until", "would", "been", "will", "over", "under", "onto", "upon",
    "still", "most", "next", "usual", "original", "local", "every", "rather", "found",
}


def tokens(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[A-Za-z][A-Za-z0-9-]+", text or "") if tok.lower() not in STOP and len(tok) > 3]


def corpus_topics(contexts: list[str], top_topics: int = 3) -> list[str]:
    counts = Counter()
    for context in contexts:
        counts.update(tok.lower() for tok in tokens(context))
    return [word for word, _ in counts.most_common(max(top_topics * 3, top_topics))]


def extract_concepts(context: str, top_topics: int = 3, top_keywords: int = 5, corpus_topic_words: list[str] | None = None) -> dict:
    words = tokens(context)
    counts = Counter(w.lower() for w in words)
    present = set(counts)
    if corpus_topic_words:
        topics = [word for word in corpus_topic_words if word in present][:top_topics]
    else:
        topics = []
    if len(topics) < top_topics:
        for word, _ in counts.most_common(top_topics):
            if word not in topics:
                topics.append(word)
            if len(topics) >= top_topics:
                break
    phrases = []
    lowered = [w.lower() for w in words]
    for i in range(len(lowered) - 1):
        phrase = f"{lowered[i]} {lowered[i+1]}"
        if phrase not in phrases:
            phrases.append(phrase)
    keywords = [word for word, _ in counts.most_common(top_keywords)]
    concepts = []
    for item in topics + keywords + phrases[:3]:
        if item not in concepts:
            concepts.append(item)
    return {"topics": topics, "keywords": keywords, "concepts": concepts}


def answer_supported(answer: str, context: str) -> bool:
    ans = {tok.lower() for tok in tokens(answer)}
    ctx = {tok.lower() for tok in tokens(context)}
    if not ans:
        return False
    return len(ans & ctx) / len(ans) >= 0.34 or answer.lower() in context.lower()


def numbers_supported(answer: str, context: str) -> bool:
    nums = re.findall(r"\d+(?:\.\d+)?", answer or "")
    return all(num in (context or "") for num in nums)


def grounded_concepts(phrases: list[str], context: str, fallback: list[str]) -> list[str]:
    ctx = {tok.lower() for tok in tokens(context)}
    kept = []
    for phrase in phrases:
        toks = {tok.lower() for tok in tokens(phrase)}
        if toks & ctx and phrase not in kept:
            kept.append(phrase)
    if len(kept) < 3:
        for item in fallback:
            if item not in kept:
                kept.append(item)
    return kept
