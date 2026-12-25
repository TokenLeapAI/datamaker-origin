from __future__ import annotations

import re

_NODE_STARTS = ("<node begin>",)
_NODE_ENDS = ("</node end>", "<node end>")
_REV_STARTS = ("<revision node begin>",)
_REV_ENDS = ("</revision node end>", "<revision node end>")
_MARKER_RE = re.compile(
    r"</?(?:revision )?node (?:begin|end)>|</?qa_pairs (?:begin|end)>",
    re.I,
)


def _first_hit(text: str, tags: tuple[str, ...]) -> tuple[int, str] | None:
    best = None
    for tag in tags:
        idx = text.find(tag)
        if idx != -1 and (best is None or idx < best[0]):
            best = (idx, tag)
    return best


def _blocks(text: str, starts: tuple[str, ...], ends: tuple[str, ...]) -> list[str]:
    found = []
    rest = text
    while True:
        start_hit = _first_hit(rest, starts)
        if start_hit is None:
            break
        after = rest[start_hit[0] + len(start_hit[1]) :]
        end_hit = _first_hit(after, ends)
        if end_hit is None:
            found.append(after)
            break
        found.append(after[: end_hit[0]])
        rest = after[end_hit[0] + len(end_hit[1]) :]
    return found


def _clean(value: str) -> str:
    return " ".join(_MARKER_RE.sub(" ", value).split())


def parse_nodes(text: str, node_type: str) -> list[dict]:
    bodies = _blocks(text, _NODE_STARTS, _NODE_ENDS)
    if any(start in text for start in _REV_STARTS):
        bodies = _blocks(text, _REV_STARTS, _REV_ENDS)
    body = "\n".join(bodies) if bodies else text
    pattern = re.compile(
        rf"{re.escape(node_type)}\s*:\s*(.+?)\n\s*Definition\s*:\s*(.+?)\n\s*Example\s*:\s*(.+?)(?=\n\s*(?:{re.escape(node_type)}\s*:)|$)",
        re.I | re.S,
    )
    nodes = []
    seen = set()
    for name, definition, example in pattern.findall(body):
        item = {
            "name": _clean(name),
            "definition": _clean(definition),
            "example": _clean(example),
        }
        key = item["name"].lower()
        if not key or key in seen:
            continue
        seen.add(key)
        nodes.append(item)
    return nodes


def parse_qa(text: str) -> list[dict]:
    body = text
    starts = ("<qa_pairs begin>",)
    ends = ("</qa_pairs end>", "<qa_pairs end>")
    bodies = _blocks(text, starts, ends)
    if bodies:
        body = "\n".join(bodies)
    pairs = []
    for question, answer in re.findall(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=(?:Q:|$))", body, re.S):
        q, a = question.strip(), answer.strip()
        if q and a:
            pairs.append({"question": q, "answer": a})
    return pairs


def parse_score(text: str) -> float:
    match = re.search(r"([01](?:\.\d+)?)", text)
    if not match:
        raise ValueError("no score")
    value = float(match.group(1))
    return max(0.0, min(1.0, value))


def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class SemanticDeduper:
    """MiniLM cosine when available; GitHub fallback is token Jaccard."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold
        self.backend = "jaccard"
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.backend = "minilm"
        except Exception:
            self._model = None
            self.backend = "jaccard"

    def similarity(self, a: str, b: str) -> float:
        if self._model is None:
            return jaccard(a, b)
        embeddings = self._model.encode([a, b], normalize_embeddings=True)
        return float((embeddings[0] * embeddings[1]).sum())


def format_nodes(nodes: list[dict], node_type: str) -> str:
    lines = []
    for node in nodes:
        lines.append(f"{node_type}: {node['name']}")
        lines.append(f"Definition: {node['definition']}")
        lines.append(f"Example: {node['example']}")
        lines.append("")
    return "\n".join(lines).strip()
