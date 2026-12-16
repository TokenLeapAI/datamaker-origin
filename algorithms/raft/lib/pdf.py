"""PDF text extraction for RAFT document loading (gorilla ``doctype=pdf`` stand-in)."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_pdf_text(path: Path) -> str:
    """Extract concatenated page text from a PDF file.

    Mirrors gorilla ``raft.py`` ``get_doc_chunks`` PDF branch (PyPDF2 → pypdf).
    Does not use SemanticChunker; callers chunk the returned text separately.
    """
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path is not a file: {path}")
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001 — surface corrupt / unreadable PDFs clearly
        raise ValueError(f"Failed to open PDF {path}: {exc}") from exc

    parts: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Failed to extract text from page {page_num} of {path}: {exc}"
            ) from exc
        parts.append(text)
    return "\n".join(parts).strip()


def pdf_document_id(path: Path) -> str:
    """Stable document id from the PDF filename stem."""
    stem = path.stem.strip()
    if not stem:
        raise ValueError(f"PDF path has empty stem (cannot derive id): {path}")
    return stem
