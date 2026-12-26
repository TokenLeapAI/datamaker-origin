# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Webpage JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Rephrase and score temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`; scoring uses at most `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `max_words` | int | Drop documents with word count **≥** this (default / smoke YAML `10000`) |
| `token_margin` | float | Allowed relative whitespace word-count change after rephrasing (paper / default `0.10`). The retry reminder always says 10%, even if this knob differs. Out-of-margin rewrites are flagged, not dropped |
| `score_chars` | int | Prefix length scored by the educational prompt (default / smoke YAML `1500`) |
| `threshold_low` / `threshold_high` | int | Reversal thresholds (paper / default `3` and `4`) |
| `random_seed` | int | Loaded from YAML (default `7`); unused by the current runner |
