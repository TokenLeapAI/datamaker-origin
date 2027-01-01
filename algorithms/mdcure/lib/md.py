from __future__ import annotations

import math
import random
import re
from collections import Counter


WEIGHTS = [1 / 9, 1 / 9, 1 / 9, 2 / 9, 2 / 9, 2 / 9]
CRITERIA = [
    "Relevance",
    "Coherence & Factuality",
    "Creativity",
    "Context Integration",
    "Inter-Document Relationships",
    "Complexity",
]
LENGTH_DIRECTION = {
    "A": "Answer briefly in 1-2 sentences.",
    "B": "Answer 'yes' or 'no'",
    "C": "Answer 'yes' or 'no'",
    "D": "Answer with a single word or brief phrase.",
    "E": "Answer with at least 5 sentences.",
    "F": "Answer with at most 5 sentences.",
}
STYLE_CHARACTERISTICS = [
    "It should be complex and require multiple-step reasoning across the documents to solve.",
    "It demands critical thinking skills to analyze, evaluate, and synthesize multiple pieces of information from the different documents.",
    "It demands integrating knowledge from multiple documents to address its multifaceted nature.",
    "It should be simple and require only a few words to answer, yet utilize supporting evidence from at least 2 documents.",
]
STYLE_TYPES = [
    "It is a Natural language inference question: Assessing if evidence supports a conclusion.",
    "It is a Paraphrasing question: Rewording a statement while retaining its meaning.",
    "It is a Summarization question: Condensing key information from a larger text.",
    "It is an Informational question: Locating a specific piece of information in the given evidence.",
]
STYLE_STYLES = [
    "It should be in the style of a command or imperative. For example, 'Write a paragraph about...' or 'Describe the...'",
    "It should be in the style of a question or interrogative. For example, 'What is the..?' or 'How do you...?'",
    "It should be in the style of a short phrase that serves as a query. For example, 'today's forecast.' or 'Donna’s car accident.'",
]
STYLE_LENGTHS = [
    "1-2 words",
    "3-4 words",
    "a phrase of at least 5-6 words",
    "1-2 sentences",
    "3-4 sentences",
    "6 sentences",
    "8 sentences",
    "10 sentences",
]
ALL_TEMPLATES = list("ABCDEFGHIJKLMN") + ["style"]


def sentences(text: str) -> list[str]:
    chunks = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        parts = re.split(r"(?<=[.!?])\s+", block)
        chunks.extend(part.strip() for part in parts if part.strip())
    return chunks


def bow(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def cosine(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[key] * right[key] for key in left.keys() & right.keys())
    norm_l = math.sqrt(sum(value * value for value in left.values()))
    norm_r = math.sqrt(sum(value * value for value in right.values()))
    if norm_l == 0 or norm_r == 0:
        return 0.0
    return dot / (norm_l * norm_r)


def context_window(sents: list[str], target: str, radius: int = 3) -> str:
    try:
        idx = sents.index(target)
    except ValueError:
        return " ".join(sents[: radius * 2 + 1])
    start = max(0, idx - radius)
    end = min(len(sents), idx + radius + 1)
    return " ".join(sents[start:end])


def snippet_pairs(cluster: dict, sim_threshold: float = 0.7, min_words: int = 10) -> list[dict]:
    articles = cluster["articles"]
    if len(articles) < 2:
        return []
    units = []
    for article in articles:
        sents = sentences(article["text"])
        for sent in sents:
            units.append({"text": sent, "doc_id": article["id"], "doc_text": article["text"], "sents": sents, "emb": bow(sent)})
    candidates = [unit for unit in units if len(unit["text"].split()) > min_words]
    if len(candidates) < 2:
        candidates = units
    best = None
    for i, left in enumerate(candidates):
        for right in candidates[i + 1 :]:
            if left["doc_id"] == right["doc_id"]:
                continue
            score = cosine(left["emb"], right["emb"])
            if score >= sim_threshold:
                continue
            if best is None or score > best[0]:
                best = (score, left, right)
    if best is None:
        left_sents = sentences(articles[0]["text"])
        right_sents = sentences(articles[1]["text"])
        if not left_sents or not right_sents:
            return []
        left = {"text": left_sents[0], "doc_text": articles[0]["text"], "sents": left_sents}
        right = {"text": right_sents[0], "doc_text": articles[1]["text"], "sents": right_sents}
        score = 0.0
    else:
        score, left, right = best
    docs = [articles[0]["text"], articles[1]["text"]]
    return [
        {
            "cluster_id": cluster["cluster_id"],
            "segment1": left["text"],
            "segment2": right["text"],
            "doc1": context_window(left["sents"], left["text"]),
            "doc2": context_window(right["sents"], right["text"]),
            "docs": docs,
            "align_score": round(score, 4),
        }
    ]


def style_options(rng: random.Random) -> dict:
    return {
        "characteristic": rng.choice(STYLE_CHARACTERISTICS),
        "type": rng.choice(STYLE_TYPES),
        "style": rng.choice(STYLE_STYLES),
        "answer_length": rng.choice(STYLE_LENGTHS),
    }


def _strip_label(text: str) -> str:
    return re.sub(
        r"^(?:\*\*)?(?:Instruction|Question|Exam Question|Contrasting Question|Query|Q|Answer|A)(?:\*\*)?\s*:\s*",
        "",
        text.strip(),
        flags=re.I,
    ).strip()


def parse_instruction_answer(raw: str) -> tuple[str, str]:
    text = raw.strip()
    patterns = [
        (r"(?:Instruction|Question|Exam Question|Contrasting Question|Query)\s*:\s*(.*?)\n(?:Answer Choices:.*?\n)?(?:Answer|A)\s*:\s*(.*)\Z", re.S | re.I),
        (r"\*\*(?:Question|Instruction)\*\*\s*:\s*(.*?)\n\*\*Answer\*\*\s*:\s*(.*)\Z", re.S | re.I),
        (r"Q:\s*(.*?)\nA:\s*(.*)\Z", re.S | re.I),
    ]
    for pattern, flags in patterns:
        match = re.search(pattern, text, flags)
        if match:
            instr = _strip_label(match.group(1))
            answer = _strip_label(match.group(2))
            if instr and answer:
                return instr, answer
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        instr = _strip_label(lines[0])
        answer = _strip_label(" ".join(lines[1:]))
        if instr and answer:
            return instr, answer
    split = re.split(r"(?<=\?)\s+", text, maxsplit=1)
    if len(split) == 2 and split[0].endswith("?"):
        return _strip_label(split[0]), _strip_label(split[1])
    return "", ""


def apply_length_direction(instruction: str, prompt_num: str) -> str:
    direction = LENGTH_DIRECTION.get(prompt_num)
    if not direction:
        return instruction
    if direction.lower() in instruction.lower():
        return instruction
    return f"{instruction} {direction}"


def parse_scores(raw: str) -> list[float]:
    scores = []
    for name in CRITERIA:
        match = re.search(re.escape(name) + r"\s*:\s*([0-9]+(?:\.[0-9]+)?)", raw, re.I)
        if match:
            scores.append(float(match.group(1)))
    if len(scores) != 6:
        nums = [float(item) for item in re.findall(r"\b[1-5](?:\.\d+)?\b", raw)]
        scores = (nums + [3.0] * 6)[:6]
    return scores


def weighted_score(scores: list[float]) -> float:
    return sum(score * weight for score, weight in zip(scores, WEIGHTS))
