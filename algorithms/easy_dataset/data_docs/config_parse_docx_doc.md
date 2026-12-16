# DOCX parse config keys

Used by `parse_docx.py` (`io_data/config/parse_docx_quick.yaml`). All keys are required. Paths / globs are relative to the config file directory unless absolute.

| Key | Type | Purpose |
|-----|------|---------|
| `docx_glob` | glob | Pattern for input `.docx` files (e.g. `../input_data/docx/*.docx`) |
| `output_dir` | path | Parent of per-run dirs (`parse-<timestamp>/`) |
| `run_log` | filename | Basename for the run log (under parse dir) |
| `write_markdown` | bool | When true, also write `markdown/{id}.md` |
| `write_html` | bool | When true, also write `html/{id}.html` (Mammoth HTML before markdownify) |
