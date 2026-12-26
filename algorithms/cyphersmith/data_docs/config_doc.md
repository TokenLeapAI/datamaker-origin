# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`schemas` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `schemas` | path | Relational schema JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `max_tokens` | int | Synthesis budget (default `2048`) |
| `score_max_tokens` | int | Likelihood-proxy regeneration budget (default `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_examples` | int | Keep the first N schemas (smoke YAML `3`) |
| `random_seed` | int | RNG seed for format / complexity / question / temperature sampling (default `7`) |
