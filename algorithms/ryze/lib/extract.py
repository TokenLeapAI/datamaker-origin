from __future__ import annotations

import html
import re

FIG_RE = re.compile(r"(?:figure|fig\.?)\s*(\d+)", re.I)
TAB_RE = re.compile(r"(?:table|tab\.?)\s*(\d+)", re.I)
CAPTION_RE = re.compile(r"^(figure|fig\.?|table|tab\.?)\s*(\d+)[\.:]\s*(.+)$", re.I)


def parse_markdown_blocks(markdown: str) -> list[dict]:
    blocks: list[dict] = []
    lines = (markdown or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            table_lines = [line]
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i].rstrip())
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines)})
            continue
        cap = CAPTION_RE.match(line.strip())
        if cap:
            kind = "figure" if cap.group(1).lower().startswith("fig") else "table"
            blocks.append({"type": "caption", "kind": kind, "label": f"{kind.title()} {cap.group(2)}", "text": line.strip()})
            i += 1
            continue
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith("|") and not CAPTION_RE.match(lines[i].strip()):
            para.append(lines[i].rstrip())
            i += 1
        text = "\n".join(para).strip()
        kind = "heading" if text.startswith("#") else "paragraph"
        blocks.append({"type": kind, "text": text})
    return blocks


def layout_from_paper(paper: dict) -> list[dict]:
    if isinstance(paper.get("layout"), list) and paper["layout"]:
        return paper["layout"]
    blocks = parse_markdown_blocks(paper.get("markdown") or "")
    layout = []
    page = 1
    for idx, block in enumerate(blocks, start=1):
        layout.append({"page": page, "block_id": f"{paper['id']}-b{idx}", **block})
        if idx % 6 == 0:
            page += 1
    return layout


def markdown_table_to_html(table_md: str) -> str:
    rows = []
    for line in table_md.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and all(set(c) <= set("-: ") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return ""
    head, body = rows[0], rows[1:]
    parts = ["<table>", "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr></thead>", "<tbody>"]
    for row in body:
        parts.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
    parts.extend(["</tbody>", "</table>"])
    return "".join(parts)


def bind_evidence(paper: dict, layout: list[dict]) -> list[dict]:
    captions = [b for b in layout if b.get("type") == "caption"]
    paragraphs = [b for b in layout if b.get("type") in {"paragraph", "heading"}]
    tables = [b for b in layout if b.get("type") == "table"]
    figures = [b for b in layout if b.get("type") == "figure"]
    elements = []
    for cap in captions:
        label = cap.get("label") or cap.get("text", "")[:20]
        kind = cap.get("kind") or ("figure" if str(label).lower().startswith("fig") else "table")
        num_match = re.search(r"(\d+)", label)
        num = num_match.group(1) if num_match else ""
        referring = []
        for para in paragraphs:
            text = para.get("text") or ""
            if kind == "figure" and FIG_RE.search(text) and (not num or num in FIG_RE.findall(text) or f"Figure {num}" in text or f"Fig. {num}" in text or f"Fig {num}" in text):
                referring.append(text)
            if kind == "table" and TAB_RE.search(text) and (not num or num in TAB_RE.findall(text)):
                referring.append(text)
        visual = ""
        structure = ""
        if kind == "figure":
            fig = next((f for f in figures if str(f.get("label") or "") == label or str(f.get("id") or "") == label), None)
            if fig:
                visual = fig.get("ocr_annotation") or fig.get("text") or ""
            structure = visual
        else:
            table = tables[0] if tables else None
            # Prefer the table nearest after this caption by scanning layout order.
            cap_idx = layout.index(cap)
            nearby = next((b for b in layout[cap_idx:] if b.get("type") == "table"), None) or table
            if nearby:
                structure = markdown_table_to_html(nearby.get("text") or "")
                visual = nearby.get("text") or ""
        elements.append(
            {
                "paper_id": paper["id"],
                "element_id": f"{paper['id']}:{label.replace(' ', '')}",
                "kind": kind,
                "label": label,
                "caption": cap.get("text") or "",
                "visual": visual,
                "structure": structure,
                "referring": referring,
                "page": cap.get("page", 1),
            }
        )
    return elements


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def overlap_ratio(a: str, b: str, n: int = 8) -> float:
    left, right = ngrams(a, n), ngrams(b, n)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)
