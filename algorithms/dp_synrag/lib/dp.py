from __future__ import annotations

import hashlib
import math
import random
from collections import Counter

from lib.parse import tokenize

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was",
    "were", "be", "this", "that", "it", "as", "at", "by", "from", "his", "her", "their", "patient",
}


def content_keywords(words: list[str], k: int) -> list[str]:
    seen = []
    for word in words:
        key = word.lower().strip()
        if len(key) < 3 or key in STOPWORDS or key in seen:
            continue
        seen.append(key)
        if len(seen) >= k:
            break
    return seen


def hashed_embedding(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    for tok in tokenize(text.lower()):
        if tok in STOPWORDS:
            continue
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def add_gaussian(vec: list[float], sigma: float, rng: random.Random) -> list[float]:
    return [v + rng.gauss(0.0, sigma) for v in vec]


def noisy_histogram(keyword_lists: list[list[str]], sigma_h: float, rng: random.Random) -> dict[str, float]:
    counts: Counter[str] = Counter()
    vocab = set()
    for words in keyword_lists:
        uniq = list(dict.fromkeys(words))
        counts.update(uniq)
        vocab.update(uniq)
    noisy = {}
    for word in sorted(vocab):
        noisy[word] = counts[word] + rng.gauss(0.0, sigma_h)
    return noisy


def top_keywords(hist: dict[str, float], r: int) -> list[str]:
    ranked = sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:r]]


def soft_cluster(docs: list[dict], keywords_by_id: dict[str, list[str]], top_words: list[str], overlap_l: int) -> dict[str, list[str]]:
    membership = {doc["id"]: 0 for doc in docs}
    clusters: dict[str, list[str]] = {word: [] for word in top_words}
    for word in reversed(top_words):
        for doc in docs:
            if membership[doc["id"]] >= overlap_l:
                continue
            bag = set(keywords_by_id.get(doc["id"], [])) | {t.lower() for t in tokenize(doc["text"])}
            text_l = doc["text"].lower()
            if word in bag or word in text_l:
                clusters[word].append(doc["id"])
                membership[doc["id"]] += 1
    return clusters


def select_threshold(sims: list[float], retrieve_k: int, eps_theta: float, rng: random.Random) -> float:
    candidates = [i / 20 for i in range(0, 21)]
    utilities = []
    for theta in candidates:
        count = sum(1 for s in sims if s > theta)
        utilities.append(-abs(count - retrieve_k))
    # exponential mechanism, sensitivity 1
    weights = [math.exp((eps_theta * u) / 2.0) for u in utilities]
    total = sum(weights) or 1.0
    pick = rng.random() * total
    acc = 0.0
    for theta, weight in zip(candidates, weights):
        acc += weight
        if pick <= acc:
            return theta
    return candidates[-1]


def clip_counts(counts: Counter, clip_c: float) -> dict[str, float]:
    clipped = {}
    for tok, val in counts.items():
        clipped[tok] = max(-clip_c, min(clip_c, float(val)))
    return clipped


def sample_token(scores: dict[str, float], tau: float, rng: random.Random) -> str:
    if not scores:
        return ""
    temp = max(tau, 1e-6)
    mx = max(scores.values())
    weights = {tok: math.exp((score - mx) / temp) for tok, score in scores.items()}
    total = sum(weights.values()) or 1.0
    pick = rng.random() * total
    acc = 0.0
    for tok, weight in weights.items():
        acc += weight
        if pick <= acc:
            return tok
    return next(iter(weights))


def aggregate_rephrases(texts: list[str], max_tokens: int, clip_c: float, tau: float, rng: random.Random) -> str:
    tokenized = [text.split()[:max_tokens] for text in texts if text.strip()]
    if not tokenized:
        return ""
    out = []
    for n in range(max_tokens):
        counts: Counter[str] = Counter()
        alive = 0
        for toks in tokenized:
            if n < len(toks):
                counts[toks[n]] += 1
                alive += 1
        if alive == 0:
            break
        token = sample_token(clip_counts(counts, clip_c), tau, rng)
        if not token:
            break
        out.append(token)
    return " ".join(out)


def movielens_to_text(item: dict) -> str:
    if item.get("text"):
        return str(item["text"])
    profile = str(item.get("profile") or "").strip()
    favorites = item.get("favorites") or []
    fav = ", ".join(str(x) for x in favorites)
    name = str(item.get("name") or item.get("id") or "User")
    return f"{name} is {profile}. In particular, this user likes {fav}.".strip()
