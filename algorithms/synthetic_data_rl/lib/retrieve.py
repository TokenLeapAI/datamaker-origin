"""Domain keyword expansion and BM25 passage retrieval."""

from __future__ import annotations

import ast
import logging
import math
import re
from collections import Counter
from typing import Callable

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def parse_synonym_list(response: str) -> list[str]:
    text = response.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError(f"Could not find synonym list in response: {response!r}")
    blob = text[start : end + 1]
    try:
        parsed = ast.literal_eval(blob)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid synonym list: {blob!r}") from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"Synonym list must be a non-empty list: {parsed!r}")
    cleaned: list[str] = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            continue
        cleaned.append(item.strip())
    if not cleaned:
        raise ValueError("Synonym list contained no usable strings")
    return cleaned


def bm25_rank(
    documents: list[str],
    query_tokens: list[str],
    *,
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Rank documents with a small pure-Python BM25Okapi implementation."""
    if not documents:
        return []
    if not query_tokens:
        return [(doc, 0.0) for doc in documents[:top_k]]

    tokenized = [tokenize(doc) for doc in documents]
    doc_lens = [len(toks) or 1 for toks in tokenized]
    avgdl = sum(doc_lens) / len(doc_lens)
    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))

    n_docs = len(documents)
    idf: dict[str, float] = {}
    for term, freq in df.items():
        idf[term] = math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))

    scores: list[float] = []
    for toks, doc_len in zip(tokenized, doc_lens):
        tf = Counter(toks)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * doc_len / avgdl)
            score += idf.get(term, 0.0) * (freq * (k1 + 1)) / denom
        scores.append(score)

    ranked = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
    out: list[tuple[str, float]] = []
    for idx in ranked[:top_k]:
        out.append((documents[idx], scores[idx]))
    return out


def retrieve_passages(
    *,
    domain: str,
    documents: list[str],
    top_k: int,
    synonyms_prompt: str,
    chat_fn: Callable[[str], str],
) -> tuple[list[str], list[str], list[tuple[str, float]]]:
    """Expand domain synonyms and BM25-retrieve top_k passages."""
    response = chat_fn(synonyms_prompt)
    keywords = parse_synonym_list(response)
    if domain.strip() and domain.strip().lower() not in {k.lower() for k in keywords}:
        keywords = [domain.strip(), *keywords]
    logger.info("Retrieval keywords (%d): %s", len(keywords), keywords)
    query_tokens = tokenize(" ".join(keywords))
    ranked = bm25_rank(documents, query_tokens, top_k=top_k)
    passages = [text for text, _ in ranked]
    logger.info("Retrieved %d passages (requested top_k=%d)", len(passages), top_k)
    return keywords, passages, ranked
