"""Mock database + vectorstore for Actor Retrieve / Query actions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class PaperEnv:
    papers: list[dict[str, Any]]
    retrieve_limit: int = 5

    def __post_init__(self) -> None:
        self._by_id = {str(p["uuid"]): p for p in self.papers}
        self._chunks: list[tuple[str, str]] = []
        for paper in self.papers:
            pid = str(paper["uuid"])
            for chunk in paper.get("chunks") or []:
                self._chunks.append((pid, str(chunk)))
            for section in paper.get("sections") or []:
                text = f"{section.get('title', '')}: {section.get('text', '')}".strip()
                if text:
                    self._chunks.append((pid, text))

    def retrieve(self, query: str, limit: int | None = None) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: query must be a non-empty string"
        top_k = limit if isinstance(limit, int) and limit > 0 else self.retrieve_limit
        tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) > 2]
        scored: list[tuple[int, str, str]] = []
        for pid, chunk in self._chunks:
            low = chunk.lower()
            score = sum(1 for tok in tokens if tok in low)
            if score:
                scored.append((score, pid, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored:
            # fallback: return first chunks
            scored = [(0, pid, chunk) for pid, chunk in self._chunks[:top_k]]
        lines = []
        for rank, (score, pid, chunk) in enumerate(scored[:top_k], start=1):
            lines.append(f"[{rank}] paper_id={pid} score={score}\n{chunk}")
        return "\n\n".join(lines) if lines else "No results."

    def query(self, sql: str) -> str:
        if not isinstance(sql, str) or not sql.strip():
            return "ERROR: sql must be a non-empty string"
        text = " ".join(sql.strip().split())
        upper = text.upper()
        if not upper.startswith("SELECT"):
            return "ERROR: only SELECT statements are supported in the mock DB"
        # Very small SQL stand-in: filter by paper_id / conference / year / LIKE title
        rows = list(self.papers)
        paper_id_match = re.search(
            r"paper_id\s*=\s*'([^']+)'", text, flags=re.IGNORECASE
        )
        if paper_id_match:
            pid = paper_id_match.group(1)
            rows = [p for p in rows if str(p["uuid"]) == pid]
        conf_match = re.search(
            r"conference\s*=\s*'([^']+)'", text, flags=re.IGNORECASE
        )
        if conf_match:
            conf = conf_match.group(1).lower()
            rows = [p for p in rows if str(p.get("conference") or "").lower() == conf]
        year_match = re.search(r"year\s*=\s*(\d{4})", text, flags=re.IGNORECASE)
        if year_match:
            year = int(year_match.group(1))
            rows = [p for p in rows if int(p.get("year") or -1) == year]
        like_match = re.search(
            r"title\s+LIKE\s+'%([^%']+)%'", text, flags=re.IGNORECASE
        )
        if like_match:
            needle = like_match.group(1).lower()
            rows = [p for p in rows if needle in str(p.get("title") or "").lower()]

        select_part = text[6:].split(" FROM ", 1)[0]
        columns = [c.strip().lower() for c in select_part.split(",")]
        if columns == ["*"]:
            columns = ["paper_id", "title", "abstract", "conference", "year"]

        out_rows = []
        for paper in rows:
            mapping = {
                "paper_id": paper["uuid"],
                "title": paper.get("title"),
                "abstract": paper.get("abstract"),
                "conference": paper.get("conference"),
                "year": paper.get("year"),
            }
            out_rows.append({col: mapping.get(col) for col in columns})
        if not out_rows:
            return "[]"
        return json_dumps(out_rows)


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)
