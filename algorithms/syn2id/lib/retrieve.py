"""TF-IDF identifier ranking stand-in + Sec. 4.3 hard-negative selection."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class RankedCandidate:
    chunk_id: str
    identifier: str
    score: float
    rank: int  # 1-based


@dataclass(frozen=True)
class PreferencePair:
    query: str
    answer: str
    positive_id: str
    negative_id: str
    positive_rank: int
    negative_rank: int
    positive_identifier: str
    negative_identifier: str


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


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


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return inter / union


class IdentifierRetriever:
    """
    Rank chunks by a weak lexical match of the query against keyword identifiers.

    Stand-in for Stage-1 generative retrieval over semantic IDs (IMPLEMENTATION.md).

    Uses 0.5 * TF-IDF cosine + 0.5 * token Jaccard on identifiers. Pure TF-IDF on
    rich keyword lists often ranks the gold chunk #1 for in-chunk queries, which
    would skip every preference example under Sec. 4.3; blending Jaccard and
    keeping identifiers (not full text) leaves room for ranking errors on
    difficult preference queries — closer to an imperfect Stage-1 model.
    """

    def __init__(self, chunk_ids: list[str], identifiers: list[str]) -> None:
        if len(chunk_ids) != len(identifiers):
            raise ValueError("chunk_ids and identifiers must have the same length")
        if not chunk_ids:
            raise ValueError("retriever requires at least one indexed chunk")
        self.chunk_ids = list(chunk_ids)
        self.identifiers = list(identifiers)
        # Use only the first few keyword phrases (before '#chunk_id') as a weak
        # ID surface — stand-in for imperfect Stage-1 identifier decoding.
        surfaces: list[str] = []
        for ident in identifiers:
            body = ident.rsplit("#", 1)[0].strip()
            parts = [p.strip() for p in body.split("|") if p.strip()]
            surfaces.append(" | ".join(parts[:3]) if parts else body)
        self._tokenized = [tokenize(surf) for surf in surfaces]
        self._token_sets = [set(toks) for toks in self._tokenized]
        self._vectors, self._idf = _tfidf_vectors(self._tokenized)

    def rank(self, query: str) -> list[RankedCandidate]:
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        tf = Counter(q_tokens)
        length = len(q_tokens) or 1
        q_vec = {
            term: (count / length) * self._idf.get(term, 0.0)
            for term, count in tf.items()
        }
        scored: list[tuple[float, int]] = []
        for idx, doc_vec in enumerate(self._vectors):
            cos = _cosine(q_vec, doc_vec)
            jac = _jaccard(q_set, self._token_sets[idx])
            score = 0.5 * cos + 0.5 * jac
            scored.append((score, idx))
        scored.sort(key=lambda row: (-row[0], row[1]))
        ranked: list[RankedCandidate] = []
        for rank, (score, idx) in enumerate(scored, start=1):
            ranked.append(
                RankedCandidate(
                    chunk_id=self.chunk_ids[idx],
                    identifier=self.identifiers[idx],
                    score=score,
                    rank=rank,
                )
            )
        return ranked


def select_hard_negative_pairs(
    *,
    query: str,
    answer: str,
    positive_id: str,
    ranked: list[RankedCandidate],
    top_k: int,
) -> list[PreferencePair]:
    """
    Paper Sec. 4.3: negatives = top-k candidates ranked higher than the positive.

    If the positive is rank 1, return no pairs (skip the query).
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    positive: RankedCandidate | None = None
    for cand in ranked:
        if cand.chunk_id == positive_id:
            positive = cand
            break
    if positive is None:
        return []
    if positive.rank == 1:
        return []

    # Candidates with better (lower) rank than the positive, limited to top_k.
    above = [c for c in ranked if c.rank < positive.rank and c.chunk_id != positive_id]
    above = above[:top_k]
    pairs: list[PreferencePair] = []
    for neg in above:
        pairs.append(
            PreferencePair(
                query=query,
                answer=answer,
                positive_id=positive.chunk_id,
                negative_id=neg.chunk_id,
                positive_rank=positive.rank,
                negative_rank=neg.rank,
                positive_identifier=positive.identifier,
                negative_identifier=neg.identifier,
            )
        )
    return pairs
