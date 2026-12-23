# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents` and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Pretraining-style document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max generation tokens |
| `reasoning` | string | Loaded from YAML; current `chat()` call does not send it to the API |
| `keep_ratio` | float | Fraction of annotated docs to keep (`k = max(1, int(n * keep_ratio))`) |

The annotation prompt is hardcoded as `prompts/annotate.md` (not a YAML key).
