# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.3`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `768`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `knn_k` | int | Neighbors kept per document (default / smoke YAML `2`) |
| `max_questions` | int | Questions requested per document (default / smoke YAML `2`) |
| `verify_threshold` | float | Minimum 0–10 verify score to keep (default / smoke YAML `8.5`) |
| `seed` | int | Loaded and passed to `random.seed`; pair sampling does not use it (default / smoke YAML `42`) |

Aggregation always starts from the first two documents and walks at most three documents.
