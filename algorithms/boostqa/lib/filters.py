from __future__ import annotations

import hashlib
import math
import re


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def hashed_embedding(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    for tok in re.findall(r"[A-Za-z0-9]+", (text or "").lower()):
        digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def token_jaccard(a: str, b: str) -> float:
    stop = {"the", "a", "an", "of", "to", "and", "in", "on", "for", "is", "what", "which"}
    left = {t for t in re.findall(r"[a-z0-9]+", (a or "").lower()) if t not in stop}
    right = {t for t in re.findall(r"[a-z0-9]+", (b or "").lower()) if t not in stop}
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def invalid_patterns(text: str) -> bool:
    if " pass" in text:
        return True
    if text.lower().endswith("answer:"):
        return True
    return bool(re.compile(r"Answer[:\s\f\n\r\t\v]*$").search(text))


def repetitive(text: str) -> bool:
    tokens = re.findall(r"[A-Za-z0-9]+", (text or "").lower())[-100:]
    for n in range(5, 16):
        grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        for idx, gram in enumerate(grams):
            count = 0
            for nxt in range(idx + n, len(grams), n):
                if gram == grams[nxt]:
                    count += 1
            if count > 5:
                return True
    return False


def format_mcq(item: dict) -> dict | None:
    question = str(item.get("question") or "").strip()
    options = item.get("options")
    if not question or not isinstance(options, list) or "answer_index" not in item:
        return None
    try:
        answer_index = int(item["answer_index"])
    except (TypeError, ValueError):
        return None
    if answer_index < 0 or answer_index >= len(options):
        return None
    labeled = []
    for i, opt in enumerate(options):
        letter = chr(65 + i)
        text = str(opt)
        prefix = f"{letter}. "
        if text.startswith(prefix):
            text = text[len(prefix) :]
        labeled.append(f"{prefix}{text}")
    blob = f"{question}\n{' '.join(labeled)}\n{labeled[answer_index]}"
    if len(blob) < 5 or invalid_patterns(blob) or repetitive(blob):
        return None
    return {
        "type": "Multiple-Choice",
        "question": question,
        "options": labeled,
        "answer_index": answer_index,
        "answer": labeled[answer_index],
        "text": f"{question}\n{labeled[answer_index]}",
    }


def format_essay(item: dict) -> dict | None:
    question = str(item.get("question") or "").strip()
    solution = item.get("solution", "")
    if isinstance(solution, list):
        solution = "\n".join(str(x) for x in solution)
    else:
        solution = str(solution or "")
    final = item.get("final_answer") or item.get("answer") or ""
    final = str(final).strip()
    if not final and "final answer" in solution.lower():
        final = solution.lower().split("final answer")[-1].strip(" :")
    if not final and solution.strip():
        final = solution.strip().split("\n")[-1].strip()
    if not question or not final:
        return None
    blob = f"{question}\n{final}"
    if len(blob) < 5 or invalid_patterns(blob) or repetitive(blob):
        return None
    return {
        "type": "Essay-Question",
        "question": question,
        "solution": solution,
        "final_answer": final,
        "text": blob,
    }
