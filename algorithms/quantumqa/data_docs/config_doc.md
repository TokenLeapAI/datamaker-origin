# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`sources` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `sources` | path | Source-note JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.2`) |
| `max_tokens` | int | Max generation tokens (default `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `dedup_cosine` | float | Drop a later seed / topic / question if token cosine vs a kept row is **>** this (paper / default `0.85`) |
| `hitl_tau` | float | If the HITL FAIL rate is **>** this, regenerate failed items once (paper / default `0.05`) |
| `topics_per_seed` | int | Max topics kept per seed (loader default `2`; smoke YAML `1`) |
