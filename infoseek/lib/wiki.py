"""Tiny Wikipedia fixture loader and title index (InfoSeek stand-in)."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote, unquote


def encode_title(title: str) -> str:
    return quote(title.strip(), safe="")


def decode_href(href: str) -> str:
    return unquote(href.strip())


def load_wiki_pages(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Wiki JSONL not found: {path}")
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a .jsonl file, got: {path}")
    pages: list[dict] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}")
        title = record.get("title")
        text = record.get("text")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Line {line_no} of {path}: missing title")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {line_no} of {path}: missing text")
        key = encode_title(title)
        if key in seen:
            raise ValueError(f"Duplicate wiki title {title!r}")
        seen.add(key)
        url = record.get("url")
        if not isinstance(url, str) or not url.strip():
            url = f"fixture://{key}"
        pages.append(
            {
                "title": title.strip(),
                "text": text.strip(),
                "url": url.strip(),
                "href": key,
            }
        )
    if not pages:
        raise ValueError(f"No wiki pages found in {path}")
    return pages


def build_title_index(pages: list[dict]) -> dict[str, dict]:
    return {page["href"]: page for page in pages}


def truncate_page_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def page_content(page: dict, *, max_chars: int) -> str:
    body = truncate_page_text(page["text"], max_chars)
    return f"{page['title']} {body}".strip()


def resolve_roots(pages: list[dict], root_titles: list[str], max_items: int) -> list[dict]:
    by_title = {p["title"]: p for p in pages}
    roots: list[dict] = []
    if root_titles:
        for title in root_titles:
            page = by_title.get(title)
            if page is None:
                raise ValueError(f"Configured root_title not in wiki fixture: {title}")
            roots.append(page)
            if len(roots) >= max_items:
                break
    else:
        roots = pages[:max_items]
    if not roots:
        raise ValueError("No root pages selected")
    return roots
