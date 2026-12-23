# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `documents` and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Documentation JSONL (`id`, `text`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature for instruct / trajectory calls |
| `max_tokens` | int | Max tokens for trajectory generation (instruct is hard-coded to 128; backward 64; committee 8) |
| `reasoning` | string | Loaded from YAML; this package’s `chat()` does not send it to the API |
| `instructions_per_doc` | int | Max seed tasks kept per document |
