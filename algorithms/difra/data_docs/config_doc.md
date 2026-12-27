# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`contexts` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `contexts` | path | Source context JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.7`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_qa` | int | QA pairs requested per context (default / smoke YAML `2`; paper `10`) |
| `top_topics` | int | Topic tokens kept per context (default / smoke YAML `3`) |
| `top_keywords` | int | Keyword tokens kept per context (default / smoke YAML `5`) |
| `seed` | int | Loaded from YAML (default / smoke YAML `7`); the current runner does not consume it |

The runner also keeps only contexts with at least 20 words and then takes the first 3 rows.
