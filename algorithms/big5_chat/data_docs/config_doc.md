# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`scenarios` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `scenarios` | path | Scenario JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.6`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `256`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `traits` | list or comma string | Big Five trait names (default all five) |
| `first_words` | int | Prefix length in whitespace tokens (default / smoke YAML `5`) |
| `seed` | int | Loaded and passed to `random.seed`; the current runner does not sample with it (default / smoke YAML `42`) |

Classification always uses temperature `0.0`. Levels are always `high` and `low`.
