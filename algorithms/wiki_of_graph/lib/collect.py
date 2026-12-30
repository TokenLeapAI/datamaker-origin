from __future__ import annotations

import re

EXCLUDED_START_WORDS = ["is", "was", "are", "were", "he", "she", "it", "they", "we", ","]
PRONOUN_STARTS = ("he", "she", "it", "they", "we", "this", "that", "these", "those")


def remove_parentheses(text: str) -> str:
    while re.search(r"\([^()]*\)", text):
        text = re.sub(r"\([^()]*\)", "", text)
    text = re.sub(r"[()]", "", text)
    text = " ".join(text.split())
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s", text.strip())
    return [part.strip() for part in parts if part.strip()]


def first_sentence(text: str) -> str:
    sentences = sentence_split(text)
    return sentences[0] if sentences else ""


def starts_excluded(sentence: str) -> bool:
    if any(sentence.startswith(word) for word in EXCLUDED_START_WORDS):
        return True
    first = re.findall(r"[A-Za-z]+", sentence[:24].lower())
    return bool(first) and first[0] in PRONOUN_STARTS
