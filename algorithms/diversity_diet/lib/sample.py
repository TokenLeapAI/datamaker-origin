from __future__ import annotations

import math
from collections import Counter


def shannon_entropy(sentences: list[str], tokenize) -> float:
    counts: Counter[str] = Counter()
    for sentence in sentences:
        counts.update(tokenize(sentence))
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((n / total) * math.log(n / total, 2) for n in counts.values())


def sentence_entropy(row: dict, tokenize) -> float:
    return shannon_entropy([row["normalized"]], tokenize)


def lee_sample(rows: list[dict], epsilon: float, max_traversals: int, tokenize, rng) -> tuple[list[dict], list[dict]]:
    start = max(rows, key=lambda row: sentence_entropy(row, tokenize))
    selected = {start["id"]: start}
    trace = []
    for traversal in range(1, max_traversals + 1):
        updated = False
        for row in rows:
            current_rows = list(selected.values())
            current = shannon_entropy([item["normalized"] for item in current_rows], tokenize)
            actions = []
            if row["id"] not in selected:
                actions.append(("add", current_rows + [row], None))
                if current_rows:
                    victim = rng.choice(current_rows)
                    replaced = [item for item in current_rows if item["id"] != victim["id"]] + [row]
                    actions.append(("replace", replaced, victim["id"]))
            elif len(current_rows) > 1:
                actions.append(("remove", [item for item in current_rows if item["id"] != row["id"]], row["id"]))
            best_action = None
            best_entropy = current
            best_rows = current_rows
            best_victim = None
            for name, candidate, victim in actions:
                entropy = shannon_entropy([item["normalized"] for item in candidate], tokenize)
                if entropy > best_entropy + epsilon:
                    best_action = name
                    best_entropy = entropy
                    best_rows = candidate
                    best_victim = victim
            if best_action:
                selected = {item["id"]: item for item in best_rows}
                updated = True
                trace.append(
                    {
                        "traversal": traversal,
                        "sentence_id": row["id"],
                        "action": best_action,
                        "victim": best_victim,
                        "entropy": best_entropy,
                        "size": len(selected),
                    }
                )
        if not updated:
            break
    return list(selected.values()), trace


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = pow(2.718281828, -value)
        return 1 / (1 + z)
    z = pow(2.718281828, value)
    return z / (1 + z)


def gradient_sample(rows: list[dict], steps: int, alpha: float, lr: float, tokenize, rng) -> tuple[list[dict], list[dict]]:
    vocab = sorted({tok for row in rows for tok in tokenize(row["normalized"])})
    index = {tok: i for i, tok in enumerate(vocab)}
    matrix = []
    for row in rows:
        counts = [0.0] * len(vocab)
        for tok in tokenize(row["normalized"]):
            counts[index[tok]] += 1.0
        matrix.append(counts)
    params = [rng.uniform(-1.0, 1.0) for _ in rows]
    trace = []
    for step in range(1, steps + 1):
        belong = [_sigmoid(value) for value in params]
        freq = [0.0] * len(vocab)
        for weight, counts in zip(belong, matrix):
            for i, count in enumerate(counts):
                freq[i] += weight * count
        total = sum(freq) or 1.0
        probs = [value / total for value in freq]
        entropy = -sum(p * math.log(p, 2) for p in probs if p > 0)
        penalty_scale = alpha * (step / steps) / len(belong)
        penalty = penalty_scale * sum(weight * (1 - weight) for weight in belong)
        loss = -entropy + penalty
        grads = [0.0] * len(rows)
        for row_i, (weight, counts) in enumerate(zip(belong, matrix)):
            dentropy = 0.0
            row_mass = sum(counts)
            for i, count in enumerate(counts):
                if count == 0 or probs[i] <= 0:
                    continue
                dprob = (count * total - row_mass * freq[i]) / (total * total)
                dentropy -= (math.log(probs[i], 2) + 1 / math.log(2)) * dprob
            dpenalty = penalty_scale * (1 - 2 * weight)
            dloss_db = -dentropy + dpenalty
            grads[row_i] = dloss_db * weight * (1 - weight)
        params = [value - lr * grad for value, grad in zip(params, grads)]
        trace.append({"step": step, "loss": loss, "entropy": entropy, "mean_belong": sum(belong) / len(belong)})
    final_belong = [_sigmoid(value) for value in params]
    if trace:
        trace[-1]["belong"] = final_belong
    selected = [row for row, weight in zip(rows, final_belong) if weight >= 0.5]
    if not selected:
        selected = [rows[max(range(len(rows)), key=lambda i: final_belong[i])]]
    return selected, trace


def patient_add_only(base: list[dict], extension: list[dict], exhaustivities: list[int], max_size: int, tokenize) -> tuple[list[dict], list[dict]]:
    diverse = list(base)
    remaining = list(extension)
    trace = []
    for exhaustivity in exhaustivities:
        found = 0
        best = None
        best_entropy = -1.0
        current = shannon_entropy([row["normalized"] for row in diverse], tokenize)
        for row in remaining:
            candidate = diverse + [row]
            entropy = shannon_entropy([item["normalized"] for item in candidate], tokenize)
            if entropy > current:
                found += 1
                if best is None or entropy > best_entropy:
                    best = row
                    best_entropy = entropy
                if found == exhaustivity:
                    diverse.append(best)
                    remaining = [item for item in remaining if item["id"] != best["id"]]
                    trace.append(
                        {
                            "exhaustivity": exhaustivity,
                            "added_id": best["id"],
                            "entropy": best_entropy,
                            "size": len(diverse),
                        }
                    )
                    found = 0
                    best = None
                    best_entropy = -1.0
                    current = shannon_entropy([item["normalized"] for item in diverse], tokenize)
                    if 0 < max_size <= len(diverse):
                        return diverse, trace
    return diverse, trace
