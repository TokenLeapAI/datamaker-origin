from __future__ import annotations

import hashlib
import math
import random


def get_turns(item: dict) -> list[dict]:
    for key in ("messages", "dialog", "conversation"):
        value = item.get(key)
        if isinstance(value, list):
            return value
    return []


def turn_role(turn: dict) -> str:
    return str(turn.get("role") or "").strip().lower()


def turn_text(turn: dict) -> str:
    text = turn.get("content")
    if text is None:
        text = turn.get("text")
    return str(text or "").strip()


def normalize_dialog(item: dict, fallback: int) -> dict | None:
    turns = []
    for turn in get_turns(item):
        if not isinstance(turn, dict):
            continue
        role = turn_role(turn)
        text = turn_text(turn)
        if role and text:
            turns.append({"role": role, "text": text, "content": text})
    if not any(t["role"] == "user" for t in turns):
        return None
    conv_id = item.get("conv_id", item.get("id", fallback))
    return {"conv_id": conv_id, "dialog": turns, "messages": [{"role": t["role"], "content": t["text"]} for t in turns]}


def hashed_embedding(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    for tok in text.lower().split():
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    return vec


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def trajectory_embedding(dialog: list[dict]) -> list[float] | None:
    texts, weights = [], []
    for turn in dialog:
        if turn["role"] != "user":
            continue
        texts.append(turn["text"])
        weights.append(max(1, len(turn["text"].split())))
    if not texts:
        return None
    dim = 64
    acc = [0.0] * dim
    total = float(sum(weights))
    for text, weight in zip(texts, weights):
        emb = hashed_embedding(text, dim)
        for i, val in enumerate(emb):
            acc[i] += val * (weight / total)
    return l2_normalize(acc)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def kmeans(vectors: list[list[float]], k: int, seed: int, iters: int = 12) -> tuple[list[int], list[list[float]]]:
    rng = random.Random(seed)
    n = len(vectors)
    k = max(1, min(k, n))
    vectors = [l2_normalize(v) for v in vectors]
    centers = [vectors[i][:] for i in rng.sample(range(n), k)]
    labels = [0] * n
    for _ in range(iters):
        for i, vec in enumerate(vectors):
            labels[i] = max(range(k), key=lambda c: cosine(vec, centers[c]))
        new_centers = []
        for c in range(k):
            members = [vectors[i] for i, lab in enumerate(labels) if lab == c]
            if not members:
                new_centers.append(centers[c])
                continue
            dim = len(members[0])
            mean = [sum(m[d] for m in members) / len(members) for d in range(dim)]
            new_centers.append(l2_normalize(mean))
        centers = new_centers
    return labels, centers


def mmr_select(indices: list[int], vectors: list[list[float]], retain_ratio: float, min_keep: int, lam: float) -> list[int]:
    n = len(indices)
    if n == 0 or n <= min_keep:
        return []
    keep_k = int(round(n * retain_ratio))
    keep_k = max(min_keep, keep_k)
    keep_k = min(keep_k, n)
    local = [l2_normalize(vectors[i]) for i in indices]
    dim = len(local[0])
    anchor = l2_normalize([sum(v[d] for v in local) / n for d in range(dim)])
    anchor_sims = [cosine(v, anchor) for v in local]
    first = max(range(n), key=lambda i: anchor_sims[i])
    selected = [first]
    remaining = set(range(n)) - {first}
    while len(selected) < keep_k and remaining:
        best_i, best_score = None, -1e9
        for i in remaining:
            max_sim = max(cosine(local[i], local[j]) for j in selected)
            score = lam * anchor_sims[i] - (1.0 - lam) * max_sim
            if score > best_score:
                best_i, best_score = i, score
        if best_i is None:
            break
        selected.append(best_i)
        remaining.remove(best_i)
    return [indices[i] for i in selected]


def extract_qa_pairs(dialog: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    i = 0
    n = len(dialog)
    while i < n:
        if dialog[i]["role"] == "user":
            question = dialog[i]["text"]
            answer = None
            j = i + 1
            while j < n:
                if dialog[j]["role"] == "assistant":
                    answer = dialog[j]["text"]
                    break
                j += 1
            if answer is not None:
                pairs.append((question, answer))
                i = j + 1
                continue
        i += 1
    return pairs


def entity_set(items: list) -> set[str]:
    return {str(e).strip().lower() for e in items if str(e).strip()}


def paper_turn_entity_score(a_entities: list, q_hist: set[str], a_prev: set[str]) -> float:
    a_set = entity_set(a_entities)
    if not a_set:
        return 0.0
    anchoring = len(a_set & q_hist) / len(a_set)
    novelty = len(a_set - a_prev) / len(a_set)
    return float(anchoring + novelty)


def entity_f1(q_entities: list, a_entities: list) -> float:
    q_set = {str(e).strip().lower() for e in q_entities if str(e).strip()}
    a_set = {str(e).strip().lower() for e in a_entities if str(e).strip()}
    if not q_set and not a_set:
        return 0.0
    tp = len(q_set & a_set)
    fp = len(a_set - q_set)
    fn = len(q_set - a_set)
    if tp == 0 and (fp > 0 or fn > 0):
        return 0.0
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return float(2.0 * precision * recall / (precision + recall + 1e-8))


def proportional_budget(total_budget: int, bin_sizes: dict) -> dict:
    total = sum(bin_sizes.values())
    if total == 0:
        return {k: 0 for k in bin_sizes}
    raw = {k: total_budget * (v / total) for k, v in bin_sizes.items()}
    mk = {k: int(math.floor(x)) for k, x in raw.items()}
    remain = total_budget - sum(mk.values())
    if remain > 0:
        frac = sorted(((k, raw[k] - mk[k]) for k in mk), key=lambda x: x[1], reverse=True)
        for i in range(remain):
            mk[frac[i % len(frac)][0]] += 1
    return mk


def unroll_dialog(item: dict) -> list[dict]:
    rows = []
    history = []
    for turn in item["dialog"]:
        if turn["role"] == "assistant" and history:
            rows.append(
                {
                    "conv_id": item["conv_id"],
                    "context": list(history),
                    "answer": turn["text"],
                }
            )
        history.append({"role": turn["role"], "content": turn["text"]})
    return rows
