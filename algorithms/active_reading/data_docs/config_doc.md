# Config keys (`quick.yaml`)

All keys are required.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL |
| `replay` | path | Replay JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `strategies_output` | filename | Strategies JSONL name |
| `synthetic_output` | filename | Synthetic JSONL name |
| `mixture_output` | filename | Mixture JSONL name |
| `completion_output` | filename | Completion JSONL name |
| `run_log` | filename | Log file name |
| `strategy_mode` | string | `agnostic` or `specific` |
| `prompt_strategy_agnostic` | stem | Prompt under `prompts/` |
| `prompt_strategy_specific` | stem | Prompt under `prompts/` |
| `prompt_instantiate` | stem | Prompt under `prompts/` |
| `strategies_per_doc` | int | Max strategies kept per doc (≥1) |
| `replay_mix_ratio` | float | Target replay fraction in [0, 1) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature |
| `max_tokens` | int | Max generation tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Thread pool size |
| `random_seed` | int | Reserved for deterministic sampling |
