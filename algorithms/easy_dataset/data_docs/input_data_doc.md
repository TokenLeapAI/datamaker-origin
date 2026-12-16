# Input data

## `docx` (directory of `.docx`)

Input for `parse_docx.py` (paper Sec. 3.1 Mammoth path). Place `.docx` files under `io_data/input_data/docx/` (matched by `docx_glob`). Document `id` is the filename stem. Binary fixtures are not shipped in this repo.

## `pdf` (directory of `.pdf`)

Input for `parse_pdf.py` (paper Sec. 3.1 pdf2md / text-layer, or optional MinerU). Place `.pdf` files under `io_data/input_data/pdf/` (matched by `pdf_glob`). Document `id` is the filename stem. Default `backend=pypdf` is text-layer only; use `backend=mineru` with `mineru_tier=basic` (or `flash`) for OCR/layout on scanned PDFs. Binary fixtures are not shipped in this repo.

## `documents` (JSONL)

Extracted document text for `run.py`. Produced by `parse_docx.py` / `parse_pdf.py`, or hand-written as a stand-in for TXT / Markdown.

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty extracted document text |
| `source_path` | no | string | Path to source `.docx` / `.pdf` when emitted by parse CLIs |
| `backend` | no | string | Present for PDF parses: `pypdf` or `mineru` |
| `extract_mode` | no | string | Present for PDF parses: `text` or `markdown` |
| `mineru_tier` | no | string | Present when PDF `backend=mineru`: `basic` or `flash` |
| `page_count` | no | int | Present for PDF parses |

Quick-run fixture: `io_data/input_data/documents.jsonl` — one short financial ASU 2023-09 excerpt.

## `eval_questions` (JSONL)

Held-out items for `eval_judge.py` (upstream LLM-as-judge path).

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique eval item id (resume key) |
| `question` | yes | string | Non-empty question text |
| `reference_answer` | yes | string | Ground-truth / teacher answer |
| `question_type` | no | string | `short_answer` or `open_ended` (default `open_ended`) |
| `model_answer` | for `judge_only` | string | Student / fine-tuned model answer to score |

Quick-run fixture: `io_data/input_data/eval_questions.jsonl` — three ASU-themed items with provided answers.
