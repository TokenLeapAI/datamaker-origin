# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents` and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Candidate web-text JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature for label / standardize / replay (eval uses `0.0`) |
| `max_tokens` | int | Max generation tokens for standardize and replay (label uses `8`; eval uses `128`) |
| `reasoning` | string | Loaded from YAML; current `chat()` call does not send it to the API |
| `min_words` | int | Rule filter: drop texts shorter than this |
| `max_words` | int | Rule filter: drop texts longer than this |
| `min_keyword_hits` | int | Rule filter: minimum GUI / tutorial keyword hits |

Prompts are hardcoded as `prompts/label_tutorial.md`, `prompts/standardize.md`, `prompts/replay.md`, and `prompts/evaluate.md` (not YAML keys).
