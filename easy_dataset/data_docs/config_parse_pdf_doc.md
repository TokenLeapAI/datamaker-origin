# PDF parse config keys

Used by `parse_pdf.py` (`io_data/config/parse_pdf_quick.yaml`, `parse_pdf_mineru_quick.yaml`). All keys are required. Paths / globs are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `pdf_glob` | glob | Pattern for input `.pdf` files (e.g. `../input_data/pdf/*.pdf`) |
| `output_dir` | path | Parent of per-run dirs (`parse-<timestamp>/`) |
| `run_log` | filename | Basename for the run log (under parse dir) |
| `backend` | string | `pypdf` (text-layer) or `mineru` (optional OCR/layout; small-model tiers only) |
| `mineru_tier` | string | `basic` (default small models) or `flash`; used only when `backend=mineru` |
| `extract_mode` | string | `markdown` or `text` (`pypdf`: text layer / light page-break MD; `mineru`: MinerU MD / plain-ish MD) |
| `write_markdown` | bool | When true, also write `markdown/{id}.md` (same body as `text`) |
