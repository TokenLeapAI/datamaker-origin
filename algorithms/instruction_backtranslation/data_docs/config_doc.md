# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `corpus`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed instruction–output JSONL |
| `corpus` | path | Unlabeled text JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Backtranslation chat temperature (default `0.4`). Scoring always uses `0.0`. |
| `max_tokens` | int | Loaded (default `256`) but **not used**: backtranslation is hard-coded to `64`, scoring to `8` |
| `reasoning` | string | Loaded (default `none`); the local `chat()` helper does not forward it to the API |
| `min_score` | float | Keep a candidate when parsed score ≥ this (default `4`) |
| `min_words` | int | Drop corpus rows with fewer whitespace tokens (default `20`; smoke YAML uses `15`) |
