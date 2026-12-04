"""PDF → text / Markdown via pypdf (text-layer) or optional MinerU (basic/flash)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from glob import glob as glob_paths
from pathlib import Path

from pypdf import PdfReader

EXTRACT_MODES = ("text", "markdown")
BACKENDS = ("pypdf", "mineru")
# Small-model local tiers only (no VLM standard/advanced).
MINERU_TIERS = ("basic", "flash")

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass(frozen=True)
class PdfConversionResult:
    doc_id: str
    source_path: Path
    text: str
    extract_mode: str
    page_count: int
    backend: str
    mineru_tier: str | None = None


def doc_id_from_path(path: Path) -> str:
    return path.stem.strip()


def _page_count(path: Path) -> int:
    return len(PdfReader(str(path)).pages)


def _page_texts(path: Path) -> tuple[list[str], int]:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        cleaned = "\n".join(line.rstrip() for line in raw.splitlines()).strip()
        if cleaned:
            pages.append(cleaned)
    return pages, len(reader.pages)


def _to_text(pages: list[str]) -> str:
    return "\n\n".join(pages).strip()


def _to_markdown(pages: list[str]) -> str:
    """Light pdf2md stand-in: page text with Markdown page breaks (no layout model)."""
    if not pages:
        return ""
    if len(pages) == 1:
        return pages[0]
    return "\n\n---\n\n".join(pages).strip()


def _markdown_to_plain(md: str) -> str:
    """Light plain-text view of MinerU Markdown (drop images; keep link labels)."""
    text = _MD_IMAGE_RE.sub("", md)
    text = _MD_LINK_RE.sub(r"\1", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def _convert_pypdf(path: Path, *, extract_mode: str) -> tuple[str, int]:
    pages, page_count = _page_texts(path)
    text = _to_markdown(pages) if extract_mode == "markdown" else _to_text(pages)
    return text, page_count


def _convert_mineru(path: Path, *, extract_mode: str, mineru_tier: str) -> tuple[str, int]:
    try:
        from mineru.parser import parse as mineru_parse
    except ImportError as exc:
        raise ImportError(
            'backend=mineru requires the optional package: pip install "mineru>=4.0,<5"'
        ) from exc

    result = mineru_parse(str(path), tier=mineru_tier)
    md = (result.markdown() or "").strip()
    text = md if extract_mode == "markdown" else _markdown_to_plain(md)
    return text, _page_count(path)


def convert_pdf(
    path: Path,
    *,
    extract_mode: str = "markdown",
    backend: str = "pypdf",
    mineru_tier: str = "basic",
    doc_id: str | None = None,
) -> PdfConversionResult:
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    mode = extract_mode.strip().lower()
    if mode not in EXTRACT_MODES:
        raise ValueError(
            f"extract_mode must be one of {list(EXTRACT_MODES)}, got: {extract_mode!r}"
        )

    backend_norm = backend.strip().lower()
    if backend_norm not in BACKENDS:
        raise ValueError(
            f"backend must be one of {list(BACKENDS)}, got: {backend!r}"
        )

    tier_norm = mineru_tier.strip().lower()
    if backend_norm == "mineru" and tier_norm not in MINERU_TIERS:
        raise ValueError(
            f"mineru_tier must be one of {list(MINERU_TIERS)} "
            f"(small-model only), got: {mineru_tier!r}"
        )

    if backend_norm == "pypdf":
        text, page_count = _convert_pypdf(path, extract_mode=mode)
        used_tier: str | None = None
    else:
        text, page_count = _convert_mineru(
            path, extract_mode=mode, mineru_tier=tier_norm
        )
        used_tier = tier_norm

    if not text:
        hint = (
            "scanned PDFs need backend=mineru"
            if backend_norm == "pypdf"
            else f"MinerU tier={tier_norm} returned empty"
        )
        raise ValueError(
            f"PDF extraction produced empty text (backend={backend_norm}, "
            f"mode={mode}; {hint}): {path}"
        )

    resolved_id = (doc_id or doc_id_from_path(path)).strip()
    if not resolved_id:
        raise ValueError(f"Document id is empty for: {path}")

    return PdfConversionResult(
        doc_id=resolved_id,
        source_path=path.resolve(),
        text=text,
        extract_mode=mode,
        page_count=page_count,
        backend=backend_norm,
        mineru_tier=used_tier,
    )


def list_pdf_files(pdf_glob: str, *, config_dir: Path) -> list[Path]:
    pattern = pdf_glob.strip()
    if not pattern:
        raise ValueError("pdf_glob must be a non-empty glob pattern")

    path = Path(pattern)
    if path.is_absolute():
        raw_matches = sorted(glob_paths(pattern))
        matches = [Path(p) for p in raw_matches]
    else:
        matches = sorted(config_dir.glob(pattern))

    files = [p.resolve() for p in matches if p.is_file() and p.suffix.lower() == ".pdf"]
    if not files:
        raise FileNotFoundError(
            f"No .pdf files matched glob '{pdf_glob}' relative to {config_dir}"
        )
    return files
