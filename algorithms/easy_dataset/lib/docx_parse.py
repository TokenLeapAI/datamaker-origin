"""DOCX → Markdown via Mammoth HTML + markdownify (upstream easy-dataset path)."""

from __future__ import annotations

from dataclasses import dataclass
from glob import glob as glob_paths
from pathlib import Path
from typing import Any

import mammoth
from markdownify import markdownify as html_to_md


@dataclass(frozen=True)
class DocxConversionResult:
    doc_id: str
    source_path: Path
    html: str
    markdown: str
    messages: tuple[str, ...]


def _ignore_image(_image: Any) -> list:
    """Drop embedded images (upstream convertImage → empty text)."""
    return []


def doc_id_from_path(path: Path) -> str:
    return path.stem.strip()


def convert_docx_to_markdown(path: Path, *, doc_id: str | None = None) -> DocxConversionResult:
    if not path.exists():
        raise FileNotFoundError(f"DOCX file not found: {path}")
    if path.suffix.lower() != ".docx":
        raise ValueError(f"Expected a .docx file, got: {path}")

    with path.open("rb") as handle:
        html_result = mammoth.convert_to_html(handle, convert_image=_ignore_image)

    html = (html_result.value or "").strip()
    markdown = html_to_md(html, heading_style="ATX").strip() if html else ""
    if not markdown:
        raise ValueError(f"DOCX conversion produced empty markdown: {path}")

    messages = tuple(
        f"{getattr(msg, 'type', 'info')}: {getattr(msg, 'message', str(msg))}"
        for msg in (html_result.messages or [])
    )
    resolved_id = (doc_id or doc_id_from_path(path)).strip()
    if not resolved_id:
        raise ValueError(f"Document id is empty for: {path}")

    return DocxConversionResult(
        doc_id=resolved_id,
        source_path=path.resolve(),
        html=html,
        markdown=markdown,
        messages=messages,
    )


def list_docx_files(docx_glob: str, *, config_dir: Path) -> list[Path]:
    pattern = docx_glob.strip()
    if not pattern:
        raise ValueError("docx_glob must be a non-empty glob pattern")

    path = Path(pattern)
    if path.is_absolute():
        raw_matches = sorted(glob_paths(pattern))
        matches = [Path(p) for p in raw_matches]
    else:
        matches = sorted(config_dir.glob(pattern))

    files = [p.resolve() for p in matches if p.is_file() and p.suffix.lower() == ".docx"]
    if not files:
        raise FileNotFoundError(
            f"No .docx files matched glob '{docx_glob}' relative to {config_dir}"
        )
    return files
