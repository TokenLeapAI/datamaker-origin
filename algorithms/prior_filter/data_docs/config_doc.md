# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

Required keys (no loader default): `documents`, `output_dir`, `scores_output`, `kept_output`, `filtered_output`, `run_log`. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `scores_output` | filename | Per-doc score JSONL name (YAML `doc_scores.jsonl`) |
| `kept_output` | filename | Kept JSONL name |
| `filtered_output` | filename | Filtered JSONL name |
| `run_log` | filename | Log file name |
| `retain_ratio` | float | Target retained fraction of eligible docs (default `0.5`) |
| `prior_mode` | string | `tf` or `tfdf` (default `tf`) |
| `tokenizer` | string | `whitespace` or `word` (default `whitespace`) |
| `subsample_ratio` | float | Fraction of docs used only to estimate priors (default `1.0`) |
| `min_tokens` | int | Docs shorter than this are ineligible and filtered (default `5`) |
