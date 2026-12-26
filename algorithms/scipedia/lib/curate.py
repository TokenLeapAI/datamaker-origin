from __future__ import annotations

import hashlib
import re
from collections import defaultdict

DISCIPLINES = [
    "computer science",
    "medicine",
    "biology",
    "chemistry",
    "mathematics",
    "physics",
    "human & social sciences",
    "engineering",
    "other STEM fields",
]

DISC_KEYWORDS = {
    "computer science": ["algorithm", "compiler", "neural", "software", "cpu"],
    "medicine": ["patient", "clinical", "diagnosis", "therapy", "hospital"],
    "biology": ["cell", "gene", "protein", "organism", "enzyme"],
    "chemistry": ["molecule", "reaction", "compound", "catalyst", "acid"],
    "mathematics": ["theorem", "proof", "lemma", "equation", "banach"],
    "physics": ["force", "energy", "quantum", "momentum", "particle"],
    "human & social sciences": ["society", "history", "policy", "culture", "education"],
    "engineering": ["circuit", "control", "signal", "mechanical", "bridge"],
}

AD_MARKERS = ("buy now", "limited offer", "advertisement", "click here")
NON_EDU_TYPES = {"advertisement", "ad", "news", "blog", "spam"}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())


def ngrams(text: str, n: int) -> set[str]:
    toks = tokenize(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def shingles(text: str, k: int = 5) -> list[str]:
    toks = tokenize(text)
    if len(toks) < k:
        return [" ".join(toks)] if toks else []
    return [" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)]


def _hash_int(value: str, seed: int) -> int:
    digest = hashlib.md5(f"{seed}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def minhash_signature(text: str, n_hashes: int) -> list[int]:
    items = shingles(text)
    if not items:
        return [0] * n_hashes
    sig = []
    for seed in range(n_hashes):
        sig.append(min(_hash_int(item, seed) for item in items))
    return sig


def minhash_lsh_drop(docs: list[dict], bands: int, rows: int) -> tuple[list[dict], list[dict]]:
    n_hashes = bands * rows
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    signatures = []
    for idx, doc in enumerate(docs):
        sig = minhash_signature(doc.get("text", ""), n_hashes)
        signatures.append(sig)
        for band in range(bands):
            key = (band, tuple(sig[band * rows : (band + 1) * rows]))
            buckets[key].append(idx)
    drop = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        keep = min(members)
        for idx in members:
            if idx != keep:
                drop.add(idx)
    kept, dropped = [], []
    for idx, doc in enumerate(docs):
        if idx in drop:
            dropped.append({**doc, "drop_reason": "minhash"})
        else:
            kept.append(doc)
    return kept, dropped


def url_dedup(docs: list[dict]) -> tuple[list[dict], list[dict]]:
    seen = set()
    kept, dropped = [], []
    for doc in docs:
        url = (doc.get("url") or "").strip()
        if url and url in seen:
            dropped.append({**doc, "drop_reason": "url"})
            continue
        if url:
            seen.add(url)
        kept.append(doc)
    return kept, dropped


def garbled_ratio(text: str) -> float:
    if not text:
        return 1.0
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 1.0
    alnum = sum(1 for ch in visible if ch.isalnum())
    return 1.0 - (alnum / len(visible))


EN_STOP = {"the", "of", "and", "to", "in", "is", "for", "that", "with"}
FR_STOP = {"le", "la", "les", "des", "une", "et", "dans", "pour", "est", "aux"}


def english_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    ascii_letters = [ch for ch in letters if "a" <= ch.lower() <= "z"]
    ascii_ratio = len(ascii_letters) / len(letters)
    toks = tokenize(text)
    en = sum(1 for tok in toks if tok in EN_STOP)
    fr = sum(1 for tok in toks if tok in FR_STOP)
    if fr > en:
        return 0.0
    return ascii_ratio


def is_educational(doc: dict) -> bool:
    category = str(doc.get("category") or "").strip().lower()
    if category in NON_EDU_TYPES:
        return False
    text = (doc.get("text") or "").lower()
    return not any(marker in text for marker in AD_MARKERS)


def keyword_discipline(text: str) -> str:
    low = (text or "").lower()
    best, score = "other STEM fields", 0
    for name, words in DISC_KEYWORDS.items():
        hits = sum(1 for word in words if word in low)
        if hits > score:
            best, score = name, hits
    return best


def chunk_text(text: str, size: int) -> list[str]:
    raw = text or ""
    if not raw:
        return []
    return [raw[i : i + size] for i in range(0, len(raw), size)]


def contaminated(text: str, bench_ngrams: set[str], n: int) -> bool:
    return bool(ngrams(text, n) & bench_ngrams)
