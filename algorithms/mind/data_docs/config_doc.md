# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `documents` and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Seed math-document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max generation tokens |
| `reasoning` | string | Loaded from YAML; this package’s `chat()` does not send it to the API |
| `styles` | string[] | Prompt stems under `prompts/` (one dialogue per seed × style) |
| `min_words` | int | Keep a dialogue if whitespace word count is ≥ this value |
