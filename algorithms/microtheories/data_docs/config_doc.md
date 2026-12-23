# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `documents` and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | QA JSONL (`id`, `question`, `answer`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature for fact extraction |
| `max_tokens` | int | Max tokens for fact extraction |
| `reasoning` | string | Loaded from YAML; this package’s `chat()` does not send it to the API |
| `top_n` | int | Max facts written to `kept.jsonl` after condensation |
| `dedup_threshold` | float | Bag-of-words cosine cutoff for soft dedup |
