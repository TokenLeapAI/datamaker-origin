# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `docs`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed instruction JSONL |
| `docs` | path | Document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.4`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `seed_keep_min` | int | Minimum seed `prompt_total_score` to keep (default / smoke YAML `3`) |
| `synth_keep_min` | int | Minimum synthetic `prompt_total_score` to keep (default / smoke YAML `3`) |
| `dedup_jaccard` | float | Token Jaccard threshold for seed dedup (default / smoke YAML `0.85`) |
| `n_demos` | int | Grounded seeds used as few-shot demos (default / smoke YAML `2`) |
| `seed` | int | Loaded and passed to `random.seed`; the current runner does not sample with it (default / smoke YAML `42`) |
