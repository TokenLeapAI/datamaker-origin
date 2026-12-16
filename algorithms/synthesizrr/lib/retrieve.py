"""TF-IDF cosine retrieval stand-in for Contriever (paper dense retriever)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class RetrievedDoc:
    corpus_id: str
    text: str
    rank: int  # 1-based
    score: float  # cosine similarity


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


def truncate_tokens(text: str, *, max_tokens: int) -> str:
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text.strip()
    return " ".join(tokens[:max_tokens]).strip()


def _tfidf_vectors(
    docs: list[list[str]],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    n_docs = len(docs)
    df: Counter[str] = Counter()
    for tokens in docs:
        df.update(set(tokens))
    idf = {
        term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df.items()
    }
    vectors: list[dict[str, float]] = []
    for tokens in docs:
        tf = Counter(tokens)
        length = len(tokens) or 1
        vec = {term: (count / length) * idf[term] for term, count in tf.items()}
        vectors.append(vec)
    return vectors, idf


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    shared = set(a) & set(b)
    if not shared:
        return 0.0
    dot = sum(a[t] * b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class TfidfRetriever:
    """
    Dense-retrieval stand-in: TF-IDF bag-of-words + cosine similarity.

    Paper uses Contriever with cosine; this keeps the same filter interface
    without downloading embedding models.
    """

    def __init__(self, corpus: list[dict]) -> None:
        if not corpus:
            raise ValueError("corpus must be non-empty")
        self.docs = [{"id": d["id"], "text": d["text"]} for d in corpus]
        self._tokenized = [tokenize(d["text"]) for d in self.docs]
        self._vectors, self._idf = _tfidf_vectors(self._tokenized)

    def retrieve(self, query: str, *, top_k: int) -> list[RetrievedDoc]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        q_tokens = tokenize(query)
        tf = Counter(q_tokens)
        length = len(q_tokens) or 1
        q_vec = {
            term: (count / length) * self._idf.get(term, 0.0)
            for term, count in tf.items()
        }
        scored: list[tuple[float, int]] = []
        for idx, doc_vec in enumerate(self._vectors):
            scored.append((_cosine(q_vec, doc_vec), idx))
        scored.sort(key=lambda row: (-row[0], row[1]))
        results: list[RetrievedDoc] = []
        for rank, (score, idx) in enumerate(scored[:top_k], start=1):
            doc = self.docs[idx]
            results.append(
                RetrievedDoc(
                    corpus_id=doc["id"],
                    text=doc["text"],
                    rank=rank,
                    score=score,
                )
            )
        return results


def filter_by_similarity(
    retrieved: list[RetrievedDoc],
    *,
    sim_min: float,
    sim_max: float,
    expansion_factor: int,
) -> list[RetrievedDoc]:
    """Keep docs with cosine in [sim_min, sim_max], up to expansion_factor."""
    if expansion_factor < 1:
        raise ValueError(f"expansion_factor must be >= 1, got {expansion_factor}")
    if not (0.0 <= sim_min <= sim_max <= 1.0):
        raise ValueError(
            f"Require 0 <= sim_min <= sim_max <= 1; got ({sim_min}, {sim_max})"
        )
    kept: list[RetrievedDoc] = []
    for doc in retrieved:
        if sim_min <= doc.score <= sim_max:
            kept.append(doc)
            if len(kept) >= expansion_factor:
                break
    return kept
